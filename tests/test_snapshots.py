"""The snapshots logging.snapshot_every keeps: which are written, what they hold, and what a resume does with them."""

import pathlib
from collections.abc import Callable
from typing import Any

import pytest
import torch

from jepa_playground import results, run, training, variants
from jepa_playground.config import load_config
from jepa_playground.eval import features
from jepa_playground.viewer import server
from tests.conftest import Crash
from tests.test_resume import RESUME, SCRIPTS, run_script, same

EVERY_EPOCH = "logging.snapshot_every=1"
CPU = torch.device("cpu")

# the snapshots of each method's two epochs, and a log record in the second epoch of each phase to stop at.
TWO_EPOCHS: dict[str, tuple[list[str], list[tuple[str | None, int]]]] = {
    "ijepa_probe": (["00000016", "00000018"], [(None, 17)]),
    "lejepa_probe": (["00000016", "00000018"], [(None, 17)]),
    "vjepa": (["00000004", "00000008"], [(None, 6)]),
    "vjepa2": (
        ["cooldown-00000004", "cooldown-00000008", "pretrain-00000004", "pretrain-00000008"],
        [("pretrain", 6), ("cooldown", 6)],
    ),
    "vjepa2_ac": (["00000003", "00000006"], [(None, 4)]),
    "lewm": (["00000018", "00000036"], [(None, 20)]),
}


def snapshots(path: pathlib.Path) -> dict[str, bytes]:
    """Returns the bytes of every file in the run's snapshot folder, a half-written one included."""

    return {file.name: file.read_bytes() for file in sorted((path / "snapshots").iterdir())}


def weights(state: dict[str, Any]) -> dict[str, Any]:
    return {key: state[key] for key in ("model", "encoder", "predictor") if key in state}


@pytest.fixture
def in_folder(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., pathlib.Path]:
    """Returns a function that trains a script in a folder of its own, so that the configs of two runs are the same."""

    def train(folder: str, script: str, *overrides: str, crash_at: Any = None) -> pathlib.Path:
        (tmp_path / folder).mkdir(exist_ok=True)
        monkeypatch.chdir(tmp_path / folder)
        run_script(script, pathlib.Path(), "run", *overrides, crash_at=crash_at)
        return tmp_path / folder / "runs" / "run"

    return train


@pytest.mark.parametrize("script", TWO_EPOCHS)
def test_snapshots_hold_the_weights_of_their_epoch_and_leave_training_unchanged(
    script: str, in_folder: Callable[..., pathlib.Path], tmp_path: pathlib.Path
) -> None:
    names, second_epochs = TWO_EPOCHS[script]

    off = in_folder("off", script)
    on = in_folder("on", script, EVERY_EPOCH)

    assert not (off / "snapshots").exists()
    assert {file.name for file in on.iterdir()} == {file.name for file in off.iterdir()} | {"snapshots"}
    assert list(snapshots(on)) == [f"{name}.pt" for name in names]
    assert (on / "metrics.jsonl").read_bytes() == (off / "metrics.jsonl").read_bytes()
    for file in off.glob("ckpt*.pt"):
        state, expected = torch.load(on / file.name), torch.load(file)
        assert same({**state, "config": None}, {**expected, "config": None})

    for index, crash_at in enumerate(second_epochs):
        with pytest.raises(Crash):
            in_folder(f"stopped{index}", script, crash_at=crash_at)
    checkpoints = [torch.load(file) for file in [*tmp_path.glob("stopped*/runs/run/ckpt*.pt"), *on.glob("ckpt*.pt")]]
    assert {(state.get("phase"), state["step"]) for state in checkpoints} == {
        (name.rpartition("-")[0] or None, int(name.rpartition("-")[2])) for name in names
    }
    config = load_config(str(on / "config.yaml"))
    for checkpoint in checkpoints:
        phase = f"{checkpoint['phase']}-" if "phase" in checkpoint else ""
        snapshot = torch.load(on / "snapshots" / f"{phase}{checkpoint['step']:08d}.pt")
        position = {key: checkpoint[key] for key in ("epoch", "step", "phase") if key in checkpoint}
        assert same(snapshot, {**weights(checkpoint), **position, "config": config})


@pytest.mark.parametrize("script", TWO_EPOCHS)
def test_a_snapshot_alone_rebuilds_the_model_evaluation_runs(
    script: str, in_folder: Callable[..., pathlib.Path], tmp_path: pathlib.Path
) -> None:
    path = in_folder("on", script, EVERY_EPOCH)
    for file in path.iterdir():
        if file.is_file():
            file.unlink()

    for file in sorted((path / "snapshots").glob("*.pt")):
        snapshot = torch.load(file)
        config, method = snapshot["config"], variants.method(snapshot["config"])
        model: Any
        if method.load_world_model is not None:
            model = method.load_world_model(config, snapshot, CPU)
        else:
            model = method.build(config, CPU, snapshot.get("phase"))[0]
            model.load_state_dict(snapshot["model"])
            assert script == "lejepa_probe" or any(name.startswith("target_encoder.") for name in snapshot["model"])
            pooled, _, _ = features.checkpoint_features(config, snapshot, "test", CPU)
            assert pooled.isfinite().all()
        state = model.state_dict()
        for key, saved in weights(snapshot).items():
            assert same({name: state[name if key == "model" else f"{key}.{name}"] for name in saved}, saved)


@pytest.mark.parametrize(
    ("overrides", "names"),
    [
        (["optimization.epochs=3", "logging.snapshot_every=2"], ["00000008", "00000012"]),
        (["optimization.epochs=4", "logging.snapshot_every=2"], ["00000008", "00000016"]),
        (["optimization.epochs=2", "logging.snapshot_every=50"], ["00000008"]),
        (["optimization.epochs=9", "optimization.max_steps=6", "logging.snapshot_every=1"], ["00000004", "00000006"]),
    ],
    ids=["interval-does-not-divide", "interval-divides", "interval-longer-than-the-run", "stopped-mid-epoch"],
)
def test_the_last_step_has_a_snapshot_whatever_the_interval(
    overrides: list[str], names: list[str], in_folder: Callable[..., pathlib.Path]
) -> None:
    path = in_folder("run", "vjepa", *overrides)

    assert list(snapshots(path)) == [f"{name}.pt" for name in names]
    last = torch.load(path / "snapshots" / f"{names[-1]}.pt")
    assert same(last["model"], torch.load(path / "ckpt.pt")["model"])


@pytest.mark.parametrize("script", TWO_EPOCHS)
def test_a_run_crashed_and_resumed_writes_the_snapshots_of_an_uninterrupted_one_byte_for_byte(
    script: str, in_folder: Callable[..., pathlib.Path]
) -> None:
    straight = in_folder("straight", script, EVERY_EPOCH)
    for crash_at in TWO_EPOCHS[script][1]:
        folder = f"crashed-{crash_at[0]}"
        with pytest.raises(Crash):
            in_folder(folder, script, EVERY_EPOCH, crash_at=crash_at)

        crashed = in_folder(folder, script, EVERY_EPOCH, *RESUME)

        assert snapshots(crashed) == snapshots(straight)


@pytest.mark.parametrize("stop", ["during the snapshot", "before the checkpoint"])
@pytest.mark.parametrize("nth", [1, 2])
def test_a_run_stopped_while_it_saves_leaves_no_half_snapshot_and_a_resume_ends_with_each_one_once(
    stop: str, nth: int, in_folder: Callable[..., pathlib.Path], tmp_path: pathlib.Path
) -> None:
    # with no checkpoint to resume, the run starts again as one given run.resume=true from the start.
    straight = in_folder("straight", "vjepa", EVERY_EPOCH, *(RESUME if nth == 1 else []))
    crashed, saved = tmp_path / "crashed" / "runs" / "run", 0
    save, save_checkpoint = torch.save, run.save_checkpoint

    def half_save(state: Any, file: pathlib.Path) -> None:
        nonlocal saved
        save(state, file)
        if file.parent.name == "snapshots":
            saved += 1
            if saved == nth:
                file.write_bytes(file.read_bytes()[:1000])
                raise Crash

    def crash_instead(*args: Any) -> None:
        nonlocal saved
        saved += 1
        if saved == nth:
            raise Crash
        save_checkpoint(*args)

    with pytest.MonkeyPatch.context() as patch, pytest.raises(Crash):
        if stop == "during the snapshot":
            patch.setattr(torch, "save", half_save)
        else:
            patch.setattr(run, "save_checkpoint", crash_instead)
        in_folder("crashed", "vjepa", EVERY_EPOCH)

    whole = nth if stop == "before the checkpoint" else nth - 1
    assert [torch.load(file)["epoch"] for file in sorted((crashed / "snapshots").glob("*.pt"))] == list(range(whole))

    in_folder("crashed", "vjepa", EVERY_EPOCH, *RESUME)

    assert snapshots(crashed) == snapshots(straight)


def test_a_resume_may_turn_snapshots_on_and_ends_as_the_run_would_have(
    in_folder: Callable[..., pathlib.Path],
) -> None:
    straight = in_folder("straight", "vjepa", EVERY_EPOCH)
    with pytest.raises(Crash):
        in_folder("crashed", "vjepa", crash_at=(None, 6))

    crashed = in_folder("crashed", "vjepa", EVERY_EPOCH, *RESUME)

    assert list(snapshots(crashed)) == ["00000008.pt"]
    assert same(torch.load(crashed / "ckpt.pt")["model"], torch.load(straight / "ckpt.pt")["model"])


def test_a_folder_of_snapshots_is_taken_for_neither_a_checkpoint_nor_a_result(
    in_folder: Callable[..., pathlib.Path],
) -> None:
    path = in_folder("run", "vjepa", EVERY_EPOCH)
    config = load_config(str(path / "config.yaml"), [f"run.dir={path.parent}", *RESUME])
    viewer = server.Viewer(("127.0.0.1", 0), path.parent)
    try:
        assert viewer.names() == ["run"]
        assert viewer.summary("run")["status"] == "finished"
        assert training.finished(config) and run.check_resume(config)
        assert results.load_results([path]) == results.load_results([path.parent]) == []

        (path / "ckpt.pt").unlink()

        assert viewer.summary("run")["status"] != "finished"
        assert not training.finished(config) and not run.check_resume(config)
    finally:
        viewer.server_close()


@pytest.mark.parametrize("script", TWO_EPOCHS)
@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("0", r"^logging\.snapshot_every is 0\. Set it to 1 or more, or to null for no snapshots\.$"),
        ("-2", r"^logging\.snapshot_every is -2\. Set it "),
        ("true", r"^logging\.snapshot_every takes int values or null, so it cannot be set to True"),
        ("0.5", r"^logging\.snapshot_every takes int values or null, so it cannot be set to 0\.5"),
    ],
)
def test_a_snapshot_interval_that_is_not_a_count_of_epochs_is_refused_before_the_run_directory_is_made(
    value: str, message: str, script: str, tmp_path: pathlib.Path
) -> None:
    _, relative_path, overrides = SCRIPTS[script]
    config_path = pathlib.Path(variants.__file__).parent / relative_path

    with pytest.raises(ValueError, match=message):
        training.read_config(str(config_path), [*overrides(tmp_path), f"logging.snapshot_every={value}"])

    assert not (tmp_path / "runs").exists()
