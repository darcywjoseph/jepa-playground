"""Both example methods go through every shared tool, found by the train module their config names."""

import json
import pathlib
import sys
from typing import Any, NamedTuple

import pytest
import torch

from jepa_playground import bench, results, run, training
from jepa_playground.config import load_config
from jepa_playground.eval import __main__ as eval_cli
from jepa_playground.eval import features
from jepa_playground.example import train as example
from tests.conftest import TINY_IMAGE_MODEL, Crash, as_overrides
from tests.toy_method import train as toy

CONFIG = str(pathlib.Path(toy.__file__).with_name("config.yaml"))


class Case(NamedTuple):
    """A method in a folder of its own and what a run of it gives."""

    config: str
    overrides: list[str]
    variant: str
    steps: int
    parameters: int
    features: tuple[int, int]
    num_classes: int


CASES = {
    "toy": Case(CONFIG, [], "tests.toy_method.train", 16, 76, (64, 4), 2),
    "example": Case(
        str(pathlib.Path(example.__file__).with_name("config.yaml")),
        as_overrides(
            {
                "runtime": {"device": "cpu"},
                "model": TINY_IMAGE_MODEL,
                "optimization": {"epochs": 2},
                "logging": {"log_every": 1},
            }
        ),
        "jepa_playground.example.train",
        8,
        446_096,
        (512, 16),
        10,
    ),
}


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_a_method_in_its_own_folder_trains_resumes_and_is_benchmarked_probed_and_tabled(
    case: Case, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def train(name: str, *overrides: str) -> dict[str, Any]:
        chosen = [f"run.dir={tmp_path}", f"run.name={name}", *case.overrides, *overrides]
        monkeypatch.setattr(sys, "argv", ["train", case.config, *chosen])
        training.main()
        state: dict[str, Any] = torch.load(tmp_path / name / "ckpt.pt")
        return state

    straight = train("straight")
    save = run.save_checkpoint

    def save_then_crash(*args: Any, **kwargs: Any) -> None:
        save(*args, **kwargs)
        raise Crash

    with monkeypatch.context() as patch, pytest.raises(Crash):
        patch.setattr(run, "save_checkpoint", save_then_crash)
        train("crashed")
    resumed = train("crashed", "run.resume=true")

    assert (resumed["epoch"], resumed["step"]) == (straight["epoch"], straight["step"]) == (1, case.steps)
    assert all(torch.equal(resumed["model"][key], value) for key, value in straight["model"].items())
    assert (tmp_path / "crashed/metrics.jsonl").read_text() == (tmp_path / "straight/metrics.jsonl").read_text()

    config = load_config(str(tmp_path / "straight/config.yaml"))
    timed = bench.run_bench(config, None, warmup=1, steps=2, data_batches=2)
    assert timed["meta"]["variant"] == case.variant
    assert timed["metrics"]["parameters_trainable"] == case.parameters
    assert timed["metrics"]["data_samples_per_second"] > 0

    (test_features, test_labels), _ = features.run_features(tmp_path / "straight", "test")
    assert test_features.shape == case.features and set(test_labels.tolist()) == set(range(case.num_classes))

    for seed in ("straight", "seed1"):
        if seed == "seed1":
            train(seed, "run.seed=1")
        monkeypatch.setattr(sys, "argv", ["eval", str(tmp_path / seed), "--device", "cpu"])
        eval_cli.main()
        result = json.loads((tmp_path / seed / "result-knn.json").read_text())
        assert result["config"]["variant"] == case.variant and 0 <= result["metrics"]["accuracy"] <= 1

    rows = results.aggregate(results.load_results([tmp_path / "straight", tmp_path / "seed1"]))
    assert {(row["kind"], row["n"]) for row in rows} == {("knn", 2), ("linear", 2)}
    assert "wrote" in capsys.readouterr().out


def test_weights_that_are_not_finite_at_the_end_of_an_epoch_stop_training_and_keep_the_last_checkpoint(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    step_of = toy.training_step

    def training_step(model: toy.Toy, batch: Any, step: int) -> dict[str, torch.Tensor]:
        terms = step_of(model, batch, step)
        if step == 15:  # the last step of the second epoch: its loss is finite and its gradient is not.
            terms["loss"].register_hook(lambda gradient: gradient * float("inf"))
        return terms

    monkeypatch.setattr(toy, "training_step", training_step)

    with pytest.raises(training.NonFiniteLoss, match="the weights are not finite after epoch 1"):
        toy.train(load_config(CONFIG, [f"run.dir={tmp_path}"]))

    saved = torch.load(next(tmp_path.glob("*/ckpt.pt")))
    assert saved["step"] == 8 and all(value.isfinite().all() for value in saved["model"].values())


@pytest.mark.parametrize("weight_decay", [0.0, 0.5])
def test_the_method_decays_its_weights_by_the_configured_weight_decay(
    weight_decay: float, tmp_path: pathlib.Path
) -> None:
    toy.train(load_config(CONFIG, [f"run.dir={tmp_path}", f"optimization.weight_decay={weight_decay}"]))

    decay, no_decay = torch.load(tmp_path / "toy" / "ckpt.pt")["optimizer"]["param_groups"]
    assert (decay["weight_decay"], no_decay["weight_decay"]) == (weight_decay, 0.0)
