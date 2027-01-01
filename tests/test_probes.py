"""kNN and linear probes on features, and the eval CLI that runs them on a run directory."""

import json
import pathlib
import re
from typing import Any

import pytest
import torch

from jepa_playground import results, run
from jepa_playground.config import load_config
from jepa_playground.eval import __main__ as eval_cli
from jepa_playground.eval import features, probes
from tests.conftest import run_cli

CPU = torch.device("cpu")
CLASSES = 10


def clusters(rows: int, spread: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (features [rows, 32], labels [rows]) drawn around one fixed centre per class."""

    centres = torch.randn(CLASSES, 32, generator=torch.Generator().manual_seed(0))
    generator = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, CLASSES, (rows,), generator=generator)
    return centres[labels] + spread * torch.randn(rows, 32, generator=generator), labels


SEPARABLE_TRAIN, SEPARABLE_TEST = clusters(1000, 0.1, seed=1), clusters(500, 0.1, seed=2)
# overlapping classes, so the heads of the grid disagree and accuracy is far from 0 and 1.
NOISY_TRAIN, NOISY_TEST = clusters(1000, 1.5, seed=3), clusters(500, 1.5, seed=4)


def shuffled(split: tuple[torch.Tensor, torch.Tensor], seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns split with its labels in random order, so they carry no information about the features."""

    features, labels = split
    return features, labels[torch.randperm(len(labels), generator=torch.Generator().manual_seed(seed))]


def test_knn_is_perfect_on_separable_classes_and_near_chance_on_random_labels() -> None:
    assert probes.knn_accuracy(*SEPARABLE_TRAIN, *SEPARABLE_TEST, CLASSES) == 1.0
    assert probes.knn_accuracy(*shuffled(NOISY_TRAIN, 0), *NOISY_TEST, CLASSES) < 0.2


def test_linear_probe_is_perfect_on_separable_classes_and_near_chance_on_random_labels() -> None:
    assert probes.linear_probe(*SEPARABLE_TRAIN, *SEPARABLE_TEST, CLASSES)[0]["accuracy"] == 1.0
    assert probes.linear_probe(*shuffled(NOISY_TRAIN, 0), *NOISY_TEST, CLASSES)[0]["accuracy"] < 0.2


def test_knn_gives_the_same_accuracy_in_chunks_and_clamps_k_to_the_train_rows() -> None:
    whole = probes.knn_accuracy(*NOISY_TRAIN, *NOISY_TEST, CLASSES, chunk_size=len(NOISY_TEST[0]))

    assert 0.2 < whole < 1.0
    assert probes.knn_accuracy(*NOISY_TRAIN, *NOISY_TEST, CLASSES, chunk_size=7) == whole
    few = (NOISY_TRAIN[0][:5], NOISY_TRAIN[1][:5])
    assert probes.knn_accuracy(*few, *NOISY_TEST, CLASSES, k=1000) == probes.knn_accuracy(
        *few, *NOISY_TEST, CLASSES, k=5
    )


def test_knn_votes_by_similarity_at_a_low_temperature() -> None:
    cosines = torch.tensor([0.95, 0.995, 0.995, 1.0])
    train = torch.stack([cosines, (1 - cosines**2).sqrt()], dim=1)
    labels = torch.tensor([0, 1, 1, 2])
    # add a second row far from all of train: its nearest has cosine 0 and class 2, and wins at both temperatures.
    test = torch.tensor([[1.0, 0.0], [0.0, -1.0]])

    # weigh class 1 for the first row: 2 * exp(-0.5) = 1.21 of its nearest at 0.01, only 2 * exp(-5) = 0.01 at 0.001.
    assert probes.knn_accuracy(train, labels, test, torch.tensor([1, 2]), 3, temperature=0.01) == 1.0
    assert probes.knn_accuracy(train, labels, test, torch.tensor([2, 2]), 3, temperature=0.001) == 1.0


def test_linear_probe_is_deterministic_for_a_seed() -> None:
    first = probes.linear_probe(*NOISY_TRAIN, *NOISY_TEST, CLASSES, seed=3)

    assert probes.linear_probe(*NOISY_TRAIN, *NOISY_TEST, CLASSES, seed=3) == first
    assert [set(part) for part in first] == [{"accuracy", "val_accuracy"}, {"lr", "weight_decay"}]


def test_linear_probe_chooses_its_head_without_the_test_labels() -> None:
    true, head = probes.linear_probe(*NOISY_TRAIN, *NOISY_TEST, CLASSES)
    random, random_head = probes.linear_probe(*NOISY_TRAIN, *shuffled(NOISY_TEST, 0), CLASSES)

    assert (random["val_accuracy"], random_head) == (true["val_accuracy"], head)
    assert random["accuracy"] < 0.2 < true["accuracy"]


@pytest.mark.parametrize("val_fraction", [0.0, 1e-4, 1.0])
def test_linear_probe_refuses_a_validation_share_that_leaves_a_side_without_rows(val_fraction: float) -> None:
    with pytest.raises(ValueError, match="val_fraction"):
        probes.linear_probe(*NOISY_TRAIN, *NOISY_TEST, CLASSES, epochs=1, val_fraction=val_fraction)


def test_cli_writes_a_result_per_probe_and_prints_a_line_each(
    run_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_cli(monkeypatch, eval_cli.main, str(run_dir), "--device", "cpu")

    lines = capsys.readouterr().out.splitlines()
    assert re.fullmatch(rf"knn: accuracy \S+, wrote {re.escape(str(run_dir / 'result-knn.json'))}", lines[0])
    assert re.fullmatch(
        rf"linear: accuracy \S+, val_accuracy \S+, wrote {re.escape(str(run_dir / 'result-linear.json'))}",
        lines[1],
    )
    assert len(lines) == 2
    for kind, metrics in (("knn", {"accuracy"}), ("linear", {"accuracy", "val_accuracy"})):
        result = json.loads((run_dir / f"result-{kind}.json").read_text())
        assert set(result) == {"schema", "kind", "metrics", "config", "data", "meta"}
        assert (result["schema"], result["kind"]) == (run.SCHEMA, kind)
        assert set(result["metrics"]) == metrics
        assert all(isinstance(value, int | float) for value in result["metrics"].values())
        assert result["config"] == load_config(str(run_dir / "config.yaml"))
        assert result["data"]["train_size"] == result["data"]["test_size"] == 512
        assert (result["data"]["checkpoint_epoch"], result["data"]["checkpoint_step"]) == (0, 1)
        assert result["meta"]["device"] == "cpu"


def test_results_average_the_scores_of_linear_probes_but_not_the_heads_they_chose(
    run_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    linear_probe, heads = probes.linear_probe, [(0.01, 0.0), (3.0, 1e-3)]
    found = []
    for lr, weight_decay in heads:
        # train one head only, so the choice is known; the result still says it was made from the default grid.
        grid = {"lrs": (lr,), "weight_decays": (weight_decay,), "epochs": 1}

        def one_head(*args: Any, grid: dict[str, Any] = grid, **settings: Any) -> Any:
            return linear_probe(*args, **settings | grid)

        monkeypatch.setattr(probes, "linear_probe", one_head)
        run_cli(monkeypatch, eval_cli.main, str(run_dir), "probe=linear", "--device", "cpu")
        found += results.load_results([run_dir / "result-linear.json"])

    assert [(row["metric"], row["n"]) for row in results.aggregate(found)] == [("accuracy", 2), ("val_accuracy", 2)]
    assert [(result["meta"]["lr"], result["meta"]["weight_decay"]) for result in found] == heads


def test_cli_counts_the_classes_of_the_data_when_training_never_sees_the_last(
    run_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read = features.run_features

    def without_last_class(
        run_dir: pathlib.Path, split: str, *args: Any
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], int]:
        (found, labels), classes = read(run_dir, split, *args)
        return (found, labels.clamp(max=CLASSES - 2) if split == "train" else labels), classes

    monkeypatch.setattr(features, "run_features", without_last_class)
    run_cli(monkeypatch, eval_cli.main, str(run_dir), "probe=knn", "--device", "cpu")

    assert json.loads((run_dir / "result-knn.json").read_text())["data"]["num_classes"] == CLASSES


def test_cli_exits_with_one_line_for_an_unknown_probe(
    run_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, eval_cli.main, str(run_dir), "probe=knn,svm", "--device", "cpu")

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.endswith(
        "\nmain: error: task is 'probe=knn,svm'; use probe= with one or more of knn, linear, "
        "or one of: plan, rollout, state_probe, analysis, agreement.\n"
    )
    assert not list(run_dir.glob("result-*.json"))


def test_cli_exits_with_one_line_for_a_missing_run_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, eval_cli.main, str(tmp_path / "missing"), "--device", "cpu")

    assert exit_info.value.code == 2
    missing = tmp_path / "missing" / "config.yaml"
    assert capsys.readouterr().err.endswith(
        f"\nmain: error: {missing} does not exist; give a run directory that has been trained.\n"
    )


def test_a_run_with_result_files_still_resumes(run_dir: pathlib.Path) -> None:
    for kind in ("knn", "linear"):
        run.write_result(
            {"schema": run.SCHEMA, "kind": kind, "metrics": {"accuracy": 0.5}}, run_dir / f"result-{kind}.json"
        )
    metrics = (run_dir / "metrics.jsonl").read_text()
    config = load_config(str(run_dir / "config.yaml"), [f"run.dir={run_dir.parent}", "run.resume=true"])

    run.start_run(config, CPU)

    assert (run_dir / "metrics.jsonl").read_text() == metrics


def test_cli_runs_a_probe_with_the_settings_given_and_refuses_one_the_probe_does_not_have(
    run_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_cli(monkeypatch, eval_cli.main, str(run_dir), "probe=knn", "k=5", "--device", "cpu")

    data = json.loads((run_dir / "result-knn.json").read_text())["data"]
    assert (data["k"], data["temperature"]) == (5, 0.07)

    with pytest.raises(SystemExit):
        run_cli(monkeypatch, eval_cli.main, str(run_dir), "probe=knn", "epochs=3", "--device", "cpu")

    assert capsys.readouterr().err.endswith(
        "main: error: probe=knn has no setting 'epochs'. Its settings: k, temperature.\n"
    )
