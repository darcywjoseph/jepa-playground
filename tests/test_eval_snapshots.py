"""The eval command's checkpoint= and phase=: which snapshot is measured, the step recorded, and what is refused."""

import functools
import json
import pathlib
import shutil
from collections.abc import Callable

import pytest
import torch

from jepa_playground import encoder, results
from jepa_playground.config import load_config
from jepa_playground.data.episodes import append_episodes
from jepa_playground.envs import toy_world
from jepa_playground.eval import __main__ as eval_cli
from jepa_playground.eval import features
from jepa_playground.variants.vjepa2 import train as vjepa2_train
from jepa_playground.viewer import server
from tests.conftest import run_cli
from tests.test_resume import run_script

CPU = torch.device("cpu")
PLAN = "plan episodes=8 horizon=2 receding_horizon=2 goal_offset_steps=8 eval_budget=8 samples=16 topk=4 iterations=2"
PROBES = "probe=knn,linear epochs=5"
ANALYSIS = "analysis episodes=6 test_fraction=0.34 goal_offset=4 horizons=1,2"

# what trains each method for 3 epochs of 4 steps; V-JEPA 2 trains for 2 in each phase.
TRAINING = {
    "ijepa": ["optimization.epochs=3", "optimization.max_steps=null", "data.batch_size=128", "optimization.lr=0.03"],
    "lewm": [
        *("optimization.epochs=3", "data.fake_data=false", "data.path=toy.lance", "data.frameskip=1"),
        *("model.image_size=64", "model.patch_size=16", "data.batch_size=64", "optimization.lr=0.003"),
    ],
    "vjepa2": [],
}
STEPS = [4, 8, 12]
Trained = Callable[[str], pathlib.Path]


@pytest.fixture(scope="module")
def trained_once(tmp_path_factory: pytest.TempPathFactory) -> Trained:
    @functools.cache
    def train(script: str) -> pathlib.Path:
        folder = tmp_path_factory.mktemp(script)
        with pytest.MonkeyPatch.context() as patch:
            patch.chdir(folder)
            append_episodes(pathlib.Path("toy.lance"), toy_world.episodes(20, 32, seed=1))
            every_epoch = "logging.snapshot_every=1"
            run_script(script, folder, "run", *TRAINING[script], f"run.dir={folder / 'runs'}", every_epoch)
        return folder

    return train


@pytest.fixture
def trained(trained_once: Trained, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Trained:
    """Returns a function that gives a copy of a run with a snapshot per epoch, which a test may change."""

    def copy(script: str) -> pathlib.Path:
        folder = trained_once(script)
        monkeypatch.chdir(folder)  # where the run's config finds its data
        return shutil.copytree(folder / "runs" / "run", tmp_path / "runs" / "run")

    return copy


@pytest.fixture
def evaluate(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    def command(path: pathlib.Path, *arguments: str) -> None:
        words = [word for argument in arguments for word in argument.split()]
        run_cli(monkeypatch, eval_cli.main, str(path), *words, "--device", "cpu")

    return command


def measured(path: pathlib.Path, kind: str) -> dict[int, dict[str, float]]:
    """Returns the metrics of each snapshot's result of kind by the step the result records."""

    files = sorted((path / "snapshots").glob(f"*/result-{kind}.json"))
    found = [json.loads(file.read_text()) for file in files]
    assert len({result["data"]["checkpoint_step"] for result in found}) == len(found)
    return {result["data"]["checkpoint_step"]: result["metrics"] for result in found}


def final(path: pathlib.Path, kind: str) -> dict[str, float]:
    metrics: dict[str, float] = json.loads((path / f"result-{kind}.json").read_text())["metrics"]
    return metrics


def outside_snapshots(path: pathlib.Path) -> dict[str, bytes]:
    files = [file for file in path.rglob("*") if file.is_file() and file.relative_to(path).parts[0] != "snapshots"]
    return {str(file.relative_to(path)): file.read_bytes() for file in files}


@pytest.mark.parametrize(
    ("script", "task", "kinds"),
    [
        ("ijepa", PROBES, ["knn", "linear"]),
        ("lewm", PLAN, ["plan"]),
        ("lewm", "rollout horizon=2 windows=20", ["rollout"]),
        ("lewm", "state_probe", ["state_probe"]),
        ("lewm", ANALYSIS, ["analysis"]),
    ],
)
def test_all_snapshots_are_measured_as_one_at_a_time_and_the_last_as_the_finished_run(
    script: str,
    task: str,
    kinds: list[str],
    trained: Trained,
    evaluate: Callable[..., None],
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = trained(script)
    one_by_one = shutil.copytree(path, tmp_path / "one-by-one")
    (one_by_one / "ckpt.pt").unlink()

    evaluate(path, task)
    before = outside_snapshots(path)
    evaluate(path, task, f"checkpoint={STEPS[0]}")
    assert outside_snapshots(path) == before
    capsys.readouterr()
    evaluate(path, task, "checkpoint=all")

    printed = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in printed[:-1]] == [f"step {step} {kind}" for step in STEPS for kind in kinds]
    assert printed[-1] == "snapshots evaluated: 3"
    assert outside_snapshots(path) == before

    for step in reversed(STEPS):
        evaluate(one_by_one, f"checkpoint={step}", task)
    for kind in kinds:
        assert list(measured(path, kind)) == STEPS
        assert measured(path, kind) == measured(one_by_one, kind)
        assert measured(path, kind)[STEPS[-1]] == final(path, kind)
    rows = results.aggregate(results.load_results([path, path / "snapshots"]))
    assert {row["n"] for row in rows} == {1}
    # few episodes are planned, so two models may well succeed on as many.
    assert task == PLAN or any(measured(path, kind)[STEPS[0]] != final(path, kind) for kind in kinds)


@pytest.mark.parametrize(
    ("script", "task", "kinds"),
    [
        ("ijepa", PROBES, ["knn", "linear"]),
        ("lewm", ANALYSIS, ["analysis"]),
        ("lewm", "rollout horizon=2 windows=20", ["rollout"]),
    ],
)
def test_a_result_follows_the_weights_in_the_snapshot_and_not_what_was_measured_before(
    script: str, task: str, kinds: list[str], trained: Trained, evaluate: Callable[..., None]
) -> None:
    path, (first, middle, last) = trained(script), STEPS
    evaluate(path, task)
    evaluate(path, task, "checkpoint=all")
    before = {step: [measured(path, kind)[step] for kind in kinds] for step in STEPS}
    assert before[first] != before[middle]

    file = path / "snapshots" / f"{middle:08d}.pt"
    weights = torch.load(path / "snapshots" / f"{first:08d}.pt")["model"]
    torch.save({**torch.load(file), "model": weights}, file)
    evaluate(path, task, "checkpoint=all")

    after = {step: [measured(path, kind)[step] for kind in kinds] for step in STEPS}
    assert after == {first: before[first], middle: before[first], last: before[last]}


@pytest.mark.parametrize(
    ("script", "task", "kinds"),
    [("ijepa", PROBES, ["knn", "linear"]), ("lewm", "rollout horizon=2 windows=20", ["rollout"])],
)
def test_a_snapshot_that_fails_is_named_and_shows_no_earlier_result_and_the_others_are_measured(
    script: str,
    task: str,
    kinds: list[str],
    trained: Trained,
    evaluate: Callable[..., None],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path, (first, middle, last) = trained(script), STEPS
    evaluate(path, task, "checkpoint=all")
    results_of = {kind: measured(path, kind) for kind in kinds}
    for file in path.glob("snapshots/*/result-*.json"):
        file.write_text(file.read_text().replace('"metrics": {', '"metrics": {"earlier": 1.0,'))
    snapshot = path / "snapshots" / f"{middle:08d}.pt"
    whole = snapshot.read_bytes()
    snapshot.write_bytes(whole[: len(whole) // 2])
    capsys.readouterr()

    with pytest.raises(SystemExit) as exit_info:
        evaluate(path, task, "checkpoint=all")

    # a message as the code is printed to stderr and exits with 1.
    assert str(exit_info.value.code).startswith(f"main: these snapshots failed:\n  step {middle}: ")
    printed = capsys.readouterr().out.splitlines()
    assert f"step {middle} failed" in printed and printed[-1] == "snapshots evaluated: 2, failed: 1"
    for kind in kinds:
        assert measured(path, kind) == {step: results_of[kind][step] for step in (first, last)}

    snapshot.write_bytes(whole)
    evaluate(path, task, "checkpoint=all")
    assert {kind: measured(path, kind) for kind in kinds} == results_of
    assert not list(path.rglob("*.old"))


def test_snapshots_that_fail_alike_share_one_line_with_the_reason(
    trained: Trained, evaluate: Callable[..., None], capsys: pytest.CaptureFixture[str]
) -> None:
    path = trained("ijepa")

    with pytest.raises(SystemExit) as exit_info:
        evaluate(path, "rollout checkpoint=all")

    assert exit_info.value.code == (
        "main: these snapshots failed:\n  step 4, step 8, step 12: "
        "variant ijepa is not a world model, so it has no rollout evaluation."
    )
    assert "Traceback" not in capsys.readouterr().err


def test_a_setting_that_is_refused_leaves_the_earlier_results(trained: Trained, evaluate: Callable[..., None]) -> None:
    path = trained("ijepa")
    evaluate(path, "probe=knn checkpoint=all")
    before = measured(path, "knn")

    for refused in ("probe=knn neighbours=5", "plan episode=5"):
        with pytest.raises(SystemExit):
            evaluate(path, refused, "checkpoint=all")

    assert measured(path, "knn") == before


def test_features_are_extracted_once_for_each_snapshot(
    trained: Trained, evaluate: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = trained("ijepa")
    evaluate(path, "probe=knn checkpoint=all")
    before = measured(path, "knn")

    monkeypatch.setattr(encoder.VisionTransformer, "forward", lambda *args: pytest.fail("the encoder ran"))
    evaluate(path, "probe=knn checkpoint=all")

    assert measured(path, "knn") == before


def test_the_snapshots_of_a_run_with_phases_are_told_apart_by_phase(
    trained: Trained, evaluate: Callable[..., None], capsys: pytest.CaptureFixture[str]
) -> None:
    path = trained("vjepa2")
    evaluate(path, "probe=knn checkpoint=4 phase=pretrain")

    file = path / "snapshots" / "pretrain-00000004" / "result-knn.json"
    assert list((path / "snapshots").glob("*/result-knn.json")) == [file]
    data = json.loads(file.read_text())["data"]
    assert (data["checkpoint_phase"], data["checkpoint_step"], data["checkpoint_epoch"]) == ("pretrain", 4, 0)
    # the clips are as long as those the phase trained on.
    config, snapshot = load_config(str(path / "config.yaml")), torch.load(path / "snapshots" / "pretrain-00000004.pt")
    model = vjepa2_train.build(config, CPU, "pretrain")[0]
    model.load_state_dict(snapshot["model"])
    clips = vjepa2_train.load_split(config, "test", "pretrain").dataset
    assert clips[0][0].shape[1] == config["phases"]["pretrain"]["num_frames"]
    expected, _ = features.extract_features(model, torch.utils.data.DataLoader(clips, batch_size=4), CPU)
    assert torch.equal(torch.load(file.parent / "features-test.pt")["features"], expected)

    capsys.readouterr()
    evaluate(path, "checkpoint=all probe=knn")
    evaluate(path, "probe=knn checkpoint=all phase=cooldown")
    evaluate(path, "probe=knn")

    lines = [line.split(" knn:")[0] for line in capsys.readouterr().out.splitlines()]
    pretrain, cooldown = ["pretrain step 4", "pretrain step 8"], ["cooldown step 4", "cooldown step 8"]
    assert lines[:5] == [*pretrain, *cooldown, "snapshots evaluated: 4"]
    assert lines[5:8] == [*cooldown, "snapshots evaluated: 2"]
    last = json.loads((path / "snapshots" / "cooldown-00000008" / "result-knn.json").read_text())
    assert last["metrics"] == final(path, "knn")


@pytest.mark.parametrize(
    ("script", "arguments", "message"),
    [
        ("ijepa", "checkpoint=5", "there is no snapshot at step 5. The run's snapshots: step 4, 8, 12."),
        ("ijepa", "checkpoint=last", "checkpoint is 'last'; give a step or all. The run's snapshots: step 4, 8, 12."),
        ("ijepa", "checkpoint=4 phase=x", "phase is 'x', which has no snapshot. The run's snapshots: step 4, 8, 12."),
        ("ijepa", "phase=x", "phase=x chooses between snapshots; give checkpoint=<step> or checkpoint=all too."),
        (
            "vjepa2",
            "checkpoint=4",
            "step 4 is in more than one phase; add phase=. The run's snapshots: pretrain 4, 8; cooldown 4, 8.",
        ),
        (
            "vjepa2",
            "checkpoint=5 phase=cooldown",
            "there is no snapshot at step 5 of cooldown. The run's snapshots: pretrain 4, 8; cooldown 4, 8.",
        ),
    ],
)
def test_a_snapshot_that_is_not_there_is_refused_with_the_ones_that_are(
    script: str,
    arguments: str,
    message: str,
    trained: Trained,
    evaluate: Callable[..., None],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = trained(script)
    # left by a save that was stopped, and by hand.
    for name in ("00000005.pt.partial", "cooldown-00000005.pt.partial", "notes.pt", "._00000004.pt"):
        (path / "snapshots" / name).touch()

    with pytest.raises(SystemExit) as exit_info:
        evaluate(path, arguments)

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == f"main: error: {message}"
    assert not list(path.rglob("result-*.json"))


def test_a_run_without_snapshots_is_told_how_to_keep_them(
    run_dir: pathlib.Path, evaluate: Callable[..., None], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        evaluate(run_dir, "checkpoint=all")

    assert "has no snapshots. Train with logging.snapshot_every=1" in capsys.readouterr().err


def test_the_results_of_snapshots_are_never_shown_as_or_averaged_with_the_finished_run(
    trained: Trained,
    evaluate: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = trained("vjepa2")
    evaluate(path, "probe=knn checkpoint=all")
    viewer = server.Viewer(("127.0.0.1", 0), path.parent)
    try:
        assert viewer.results(["run"]) == [] and viewer.summary("run")["results"] == {}
        assert viewer.summary("run")["status"] != "finished"  # a run with phases is finished once it has a result
        for given in (path, path.parent):
            with pytest.raises(SystemExit):
                run_cli(monkeypatch, results.main, str(given))
            assert capsys.readouterr().err.endswith(
                "no result-*.json files found. Results of snapshots are not in the table of a run. "
                f"To see them, give: {path / 'snapshots'}.\n"
            )

        evaluate(path, "probe=knn")
        assert viewer.summary("run")["results"] == {"knn": final(path, "knn")}
        assert [(row["kind"], row["n"]) for row in viewer.results(["run"])] == [("knn", 1)]
    finally:
        viewer.server_close()

    capsys.readouterr()
    run_cli(monkeypatch, results.main, str(path.parent))
    printed = capsys.readouterr().out
    assert printed.count(" knn ") == 1 and f"give: {path / 'snapshots'}." in printed and "No results yet" not in printed

    together = results.load_results([path, path / "snapshots"])
    assert [row["n"] for row in results.aggregate(together)] == [1] * 5
    run_cli(monkeypatch, results.main, str(path), str(path / "snapshots"))
    lines = capsys.readouterr().out.splitlines()
    pretrain, cooldown = [["pretrain", "4"], ["pretrain", "8"]], [["cooldown", "4"], ["cooldown", "8"]]
    assert [line.split()[3:-5] for line in lines[1:]] == [*pretrain, *cooldown, ["cooldown", "8", "(final)"]]
