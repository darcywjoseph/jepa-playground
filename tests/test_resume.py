"""Resuming a run with run.resume=true: it must end exactly where a run that was never interrupted ends."""

import functools
import json
import math
import pathlib
import re
import shutil
from collections.abc import Callable
from types import ModuleType
from typing import Any

import pytest
import torch

from jepa_playground import run, training
from jepa_playground.config import load_config
from jepa_playground.variants.ijepa import train as ijepa_train
from jepa_playground.variants.lejepa import train as lejepa_train
from jepa_playground.variants.lewm import train as lewm_train
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa2 import train as vjepa2_train
from jepa_playground.variants.vjepa2 import train_ac
from tests.conftest import IJEPA_CONFIG, TINY_IMAGE_MODEL, Crash, as_overrides, read_jsonl, shipped_config
from tests.test_run import META
from tests.test_train_smoke import (
    AC_CONFIG,
    LEJEPA_CONFIG,
    LEWM_CONFIG,
    TINY_LEJEPA_MODEL,
    TINY_LEWM_MODEL,
    TINY_VIDEO_MODEL,
    VJEPA2_CONFIG,
    VJEPA_CONFIG,
    ac_overrides,
    logged,
    run_main,
)

RESUME = ["run.resume=true"]


def ijepa_overrides(tmp_path: pathlib.Path) -> list[str]:
    """Epoch 0 runs 16 steps (512 fake images in batches of 32); epoch 1 stops at max_steps after 2."""

    return as_overrides(
        {
            "runtime": {"device": "cpu"},
            "data": {"data_dir": str(tmp_path / "no-data"), "batch_size": 32, "num_workers": 0, "fake_data": True},
            "model": TINY_IMAGE_MODEL,
            "optimization": {"epochs": 2, "max_steps": 18},
            "run": {"dir": str(tmp_path / "runs")},
            "logging": {"log_every": 1, "diagnostics_every": 2},
        }
    )


def ijepa_probe_overrides(tmp_path: pathlib.Path) -> list[str]:
    """As ijepa_overrides, with the online probe on and a kNN check every 2 epochs."""

    return [*ijepa_overrides(tmp_path), "eval.online_probe=true", "eval.knn_every=2"]


def lejepa_overrides(tmp_path: pathlib.Path) -> list[str]:
    """As ijepa_overrides: 16 steps in epoch 0, each of 32 fake images in 4 views, then 2 in epoch 1."""

    return as_overrides(
        {
            "runtime": {"device": "cpu"},
            "data": {"data_dir": str(tmp_path / "no-data"), "batch_size": 32, "num_workers": 0, "fake_data": True},
            "model": TINY_LEJEPA_MODEL,
            "optimization": {"epochs": 2, "max_steps": 18},
            "run": {"dir": str(tmp_path / "runs")},
            "logging": {"log_every": 1, "diagnostics_every": 2},
        }
    )


def lejepa_probe_overrides(tmp_path: pathlib.Path) -> list[str]:
    """As lejepa_overrides, with the online probe on and a kNN check every 2 epochs."""

    return [*lejepa_overrides(tmp_path), "eval.online_probe=true", "eval.knn_every=2"]


def vjepa_overrides(tmp_path: pathlib.Path) -> list[str]:
    """2 epochs of 4 steps: 17 fake training videos in batches of 4."""

    return as_overrides(
        {
            "runtime": {"device": "cpu"},
            "data": {"data_dir": str(tmp_path / "no-data"), "batch_size": 4, "num_workers": 0, "fake_data": True},
            "model": {"num_frames": 4, **TINY_VIDEO_MODEL},
            "optimization": {"epochs": 2},
            "run": {"dir": str(tmp_path / "runs")},
            "logging": {"log_every": 1, "diagnostics_every": 2},
        }
    )


def vjepa_probe_overrides(tmp_path: pathlib.Path) -> list[str]:
    """As vjepa_overrides, with the online probe on and a kNN check every 2 epochs."""

    return [*vjepa_overrides(tmp_path), "eval.online_probe=true", "eval.knn_every=2"]


def vjepa2_overrides(tmp_path: pathlib.Path) -> list[str]:
    """2 epochs of 4 steps in each phase."""

    phase = {"batch_size": 4, "epochs": 2, "max_steps": None}
    return as_overrides(
        {
            "runtime": {"device": "cpu"},
            "data": {"data_dir": str(tmp_path / "no-data"), "num_workers": 0, "fake_data": True},
            "model": TINY_VIDEO_MODEL,
            "phases": {"pretrain": {"num_frames": 4, **phase}, "cooldown": {"num_frames": 8, **phase}},
            "run": {"dir": str(tmp_path / "runs")},
            "logging": {"log_every": 1, "diagnostics_every": 2},
        }
    )


def vjepa2_probe_overrides(tmp_path: pathlib.Path) -> list[str]:
    """As vjepa2_overrides, with the online probe on and a kNN check every 2 epochs of each phase."""

    return [*vjepa2_overrides(tmp_path), "eval.online_probe=true", "eval.knn_every=2"]


def ac_resume_overrides(tmp_path: pathlib.Path) -> list[str]:
    """2 epochs of 3 steps."""

    return ac_overrides(tmp_path, encoder_checkpoint=None)


def lewm_overrides(tmp_path: pathlib.Path) -> list[str]:
    """2 epochs of 15 steps: windows of the fake episodes in batches of 8, with 3 of the 6 episodes held out."""

    return as_overrides(
        {
            "runtime": {"device": "cpu"},
            "data": {"batch_size": 8, "num_workers": 0, "fake_data": True, "test_fraction": 0.35},
            "model": TINY_LEWM_MODEL,
            "optimization": {"epochs": 2},
            "run": {"dir": str(tmp_path / "runs")},
            "logging": {"log_every": 1, "diagnostics_every": 2},
        }
    )


SCRIPTS: dict[str, tuple[ModuleType, str, Callable[[pathlib.Path], list[str]]]] = {
    "ijepa": (ijepa_train, IJEPA_CONFIG, ijepa_overrides),
    "ijepa_probe": (ijepa_train, IJEPA_CONFIG, ijepa_probe_overrides),
    "lejepa": (lejepa_train, LEJEPA_CONFIG, lejepa_overrides),
    "lejepa_probe": (lejepa_train, LEJEPA_CONFIG, lejepa_probe_overrides),
    "vjepa": (vjepa_train, VJEPA_CONFIG, vjepa_overrides),
    "vjepa_probe": (vjepa_train, VJEPA_CONFIG, vjepa_probe_overrides),
    "vjepa2": (vjepa2_train, VJEPA2_CONFIG, vjepa2_overrides),
    "vjepa2_probe": (vjepa2_train, VJEPA2_CONFIG, vjepa2_probe_overrides),
    "vjepa2_ac": (train_ac, AC_CONFIG, ac_resume_overrides),
    "lewm": (lewm_train, LEWM_CONFIG, lewm_overrides),
}


def run_script(script: str, tmp_path: pathlib.Path, name: str, *extra: str, crash_at: Any = None) -> str:
    """Runs script's main() as run name and returns what it printed; raises Crash at log record (phase, step)."""

    module, relative_path, overrides = SCRIPTS[script]
    log = run.log

    def crashing_log(path: pathlib.Path, record: dict[str, Any]) -> None:
        if (record.get("phase"), record["step"]) == crash_at:
            raise Crash
        log(path, record)

    with pytest.MonkeyPatch.context() as monkeypatch, logged() as output:
        monkeypatch.setattr(run, "log", crashing_log)
        run_main(monkeypatch, training.main, relative_path, [*overrides(tmp_path), f"run.name={name}", *extra])
    return output.getvalue()


def same(first: Any, second: Any) -> bool:
    """Exact equality of nested dicts and lists holding tensors."""

    if isinstance(first, torch.Tensor):
        return isinstance(second, torch.Tensor) and torch.equal(first, second)
    if isinstance(first, dict):
        return (
            isinstance(second, dict) and first.keys() == second.keys() and all(same(first[k], second[k]) for k in first)
        )
    if isinstance(first, list | tuple):
        return len(first) == len(second) and all(same(a, b) for a, b in zip(first, second, strict=True))
    return bool(first == second)


def records(path: pathlib.Path) -> list[dict[str, Any]]:
    return read_jsonl(path / "metrics.jsonl")


def printed_steps(output: str) -> list[tuple[str | None, int]]:
    """Returns (phase, step) of each step a script printed, phase None for scripts without phases."""

    lines = re.findall(r"^(?:\[(\w+)\] )?epoch \d+ step (\d+) loss ", output, re.MULTILINE)
    return [(phase or None, int(step)) for phase, step in lines]


def saved_steps(path: pathlib.Path) -> dict[str | None, int]:
    """Returns the next step to run of each phase that has a checkpoint in path."""

    checkpoints = [torch.load(checkpoint) for checkpoint in path.glob("*.pt")]
    return {checkpoint.get("phase"): checkpoint["step"] for checkpoint in checkpoints}


def assert_same_run(path: pathlib.Path, expected: pathlib.Path) -> None:
    """Checks path ends with the checkpoints and metrics of expected; the configs differ in name and resume only."""

    files = {child.name for child in expected.iterdir()}
    assert {child.name for child in path.iterdir()} == files
    for name in files - {"config.yaml", "meta.json", "metrics.jsonl"}:
        checkpoint, expected_checkpoint = torch.load(path / name), torch.load(expected / name)
        del checkpoint["config"], expected_checkpoint["config"]
        for key in checkpoint:
            assert same(checkpoint[key], expected_checkpoint[key]), f"{name}: {key} differs"
    assert (path / "metrics.jsonl").read_bytes() == (expected / "metrics.jsonl").read_bytes()


@pytest.fixture(scope="module")
def straight_run(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], pathlib.Path]:
    """Returns the directory of an uninterrupted run of a script, running it on first use."""

    tmp_path = tmp_path_factory.mktemp("straight")

    @functools.cache
    def straight(script: str) -> pathlib.Path:
        run_script(script, tmp_path, script)
        return tmp_path / "runs" / script

    return straight


@pytest.mark.parametrize(
    ("script", "crash_at"),
    [
        ("ijepa", (None, 17)),
        ("lejepa_probe", (None, 17)),
        ("vjepa", (None, 6)),
        ("vjepa2", ("pretrain", 6)),
        ("vjepa2", ("cooldown", 1)),
        ("vjepa2", ("cooldown", 6)),
        ("vjepa2_ac", (None, 4)),
        ("lewm", (None, 20)),
        ("vjepa_probe", (None, 6)),
        ("vjepa2_probe", ("cooldown", 1)),
        ("vjepa2_probe", ("cooldown", 6)),
    ],
    ids=[
        "ijepa",
        "lejepa_probe",
        "vjepa",
        "vjepa2-pretrain",
        "vjepa2-cooldown-before-save",
        "vjepa2-cooldown",
        "vjepa2_ac",
        "lewm",
        "vjepa_probe",
        "vjepa2_probe-cooldown-before-save",
        "vjepa2_probe-cooldown",
    ],
)
def test_a_run_crashed_mid_epoch_and_resumed_ends_exactly_as_an_uninterrupted_run(
    script: str,
    crash_at: tuple[str | None, int],
    tmp_path: pathlib.Path,
    straight_run: Callable[[str], pathlib.Path],
) -> None:
    straight, crashed = straight_run(script), tmp_path / "runs" / "crashed"
    with pytest.raises(Crash):
        run_script(script, tmp_path, "crashed", crash_at=crash_at)
    saved = saved_steps(crashed)
    assert saved, "the run crashed before its first checkpoint, so there is nothing to resume"
    config = load_config(str(crashed / "config.yaml"))
    assert not training.finished(config)

    output = run_script(script, tmp_path, "crashed", *RESUME)

    assert training.finished(config)
    assert_same_run(crashed, straight)
    expected = [(record.get("phase"), record["step"]) for record in records(straight) if "loss" in record]
    assert printed_steps(output) == [(phase, step) for phase, step in expected if step >= saved.get(phase, 0)]


@pytest.mark.parametrize(
    ("script", "knn_at"),
    [
        ("ijepa", [(None, 1, 17)]),
        ("lejepa", [(None, 1, 17)]),
        ("vjepa", [(None, 1, 7)]),
        ("vjepa2", [("pretrain", 1, 7), ("cooldown", 1, 7)]),
    ],
)
def test_the_online_probe_leaves_the_run_unchanged_and_only_adds_its_metrics(
    script: str, knn_at: list[tuple[str | None, int, int]], straight_run: Callable[[str], pathlib.Path]
) -> None:
    plain, probed = straight_run(script), straight_run(f"{script}_probe")

    for file in plain.glob("ckpt*.pt"):
        checkpoint, probed_checkpoint = torch.load(file), torch.load(probed / file.name)
        assert probed_checkpoint.keys() - checkpoint.keys() == {"probe"}
        for key in checkpoint.keys() - {"config"}:
            assert same(probed_checkpoint[key], checkpoint[key]), f"{file.name}: {key} differs"

    other_records = [record for record in records(probed) if "knn_acc" not in record]
    for record, plain_record in zip(other_records, records(plain), strict=True):
        probe = {} if "rankme" in record else {key: record[key] for key in ("probe_loss", "probe_acc")}
        assert record == {**plain_record, **probe}
    knn_records = [record for record in records(probed) if "knn_acc" in record]
    assert [(record.get("phase"), record["epoch"], record["step"]) for record in knn_records] == knn_at
    assert all(0 <= record["knn_acc"] <= 1 for record in knn_records)


def test_the_vjepa2_probe_keeps_training_from_pretrain_into_the_cooldown(
    straight_run: Callable[[str], pathlib.Path],
) -> None:
    probed = [record for record in records(straight_run("vjepa2_probe")) if "probe_loss" in record]
    first = {phase: next(record for record in probed if record["phase"] == phase) for phase in ("pretrain", "cooldown")}

    # a new head has zero weights, so its first loss on the 4 fake classes is exactly ln 4.
    assert first["pretrain"]["probe_loss"] == pytest.approx(math.log(4))
    assert first["cooldown"]["probe_loss"] != pytest.approx(math.log(4))


def test_a_run_crashed_while_logging_its_knn_check_resumes_to_the_uninterrupted_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, straight_run: Callable[[str], pathlib.Path]
) -> None:
    crashed, log = tmp_path / "runs" / "crashed", run.log

    def crashing_log(path: pathlib.Path, record: dict[str, Any]) -> None:
        if "knn_acc" in record:
            raise Crash
        log(path, record)

    monkeypatch.setattr(run, "log", crashing_log)
    with pytest.raises(Crash):
        run_script("ijepa_probe", tmp_path, "crashed")
    monkeypatch.undo()

    output = run_script("ijepa_probe", tmp_path, "crashed", *RESUME)

    assert printed_steps(output) == [(None, 16), (None, 17)]
    assert len(re.findall(r" probe_loss \S+ probe_acc \S+$", output, re.MULTILINE)) == 2
    assert re.search(r"^epoch 1 knn_acc \S+$", output, re.MULTILINE)
    assert_same_run(crashed, straight_run("ijepa_probe"))


def test_resume_of_a_finished_run_keeps_its_last_knn_record(
    tmp_path: pathlib.Path, straight_run: Callable[[str], pathlib.Path]
) -> None:
    finished = shutil.copytree(straight_run("ijepa_probe"), tmp_path / "runs" / "ijepa_probe")
    before = records(finished)

    run_script("ijepa_probe", tmp_path, "ijepa_probe", *RESUME)

    assert records(finished) == before


def test_resume_refuses_a_changed_key_and_names_it(tmp_path: pathlib.Path) -> None:
    run_script("vjepa", tmp_path, "first", "optimization.max_steps=2")
    path = tmp_path / "runs" / "first"
    before = {child.name: child.read_bytes() for child in path.iterdir()}

    overrides = [*vjepa_overrides(tmp_path), "run.name=first", "optimization.max_steps=2", *RESUME]
    with pytest.raises(ValueError, match=r"optimization\.lr"):
        run.start_run(shipped_config(VJEPA_CONFIG, [*overrides, "optimization.lr=0.5"]), torch.device("cpu"))

    assert {child.name: child.read_bytes() for child in path.iterdir()} == before


def test_resume_accepts_a_moved_run_with_other_data_dir_and_logging_intervals(tmp_path: pathlib.Path) -> None:
    with pytest.raises(Crash):
        run_script("vjepa", tmp_path, "first", crash_at=(None, 6))
    shutil.move(tmp_path / "runs", tmp_path / "moved")

    changed = [f"run.dir={tmp_path / 'moved'}", f"data.data_dir={tmp_path / 'other'}", "logging.log_every=7"]
    changed += ["logging.diagnostics_every=3", "logging.diagnostics=full"]
    output = run_script("vjepa", tmp_path, "first", *RESUME, *changed)

    assert printed_steps(output) == [(None, 7)]
    meta = json.loads((tmp_path / "moved" / "first" / "meta.json").read_text())
    assert [set(resumed) for resumed in meta["resumes"]] == [META - {"kind"}]


def test_resume_of_a_finished_run_runs_no_steps_and_leaves_it_unchanged(tmp_path: pathlib.Path) -> None:
    run_script("vjepa", tmp_path, "first", "optimization.max_steps=2")
    path = tmp_path / "runs" / "first"
    before = {name: (path / name).read_bytes() for name in ("ckpt.pt", "metrics.jsonl", "config.yaml")}

    output = run_script("vjepa", tmp_path, "first", "optimization.max_steps=2", *RESUME)

    assert "already finished" in output
    assert printed_steps(output) == []
    assert {name: (path / name).read_bytes() for name in before} == before


def test_resume_without_a_checkpoint_starts_the_run_afresh(
    tmp_path: pathlib.Path, straight_run: Callable[[str], pathlib.Path]
) -> None:
    crashed = tmp_path / "runs" / "crashed"
    with pytest.raises(Crash):
        run_script("vjepa", tmp_path, "crashed", crash_at=(None, 2))
    assert not (crashed / "ckpt.pt").exists()

    output = run_script("vjepa", tmp_path, "crashed", *RESUME)

    assert printed_steps(output) == [(None, step) for step in range(8)]
    assert_same_run(crashed, straight_run("vjepa"))
    assert load_config(str(crashed / "config.yaml"))["run"]["resume"] is True


def test_resume_with_a_changed_key_exits_with_one_line_naming_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module, relative_path, _ = SCRIPTS["ijepa"]
    overrides = [f"run.dir={tmp_path}", "runtime.device=cpu"]
    path = run.start_run(shipped_config(relative_path, overrides), torch.device("cpu"))
    (path / "ckpt.pt").touch()
    # If the change were wrongly accepted, fail here rather than start a real training.
    monkeypatch.setattr(module, "build", lambda *args: pytest.fail("main() resumed with a changed config"))

    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, training.main, relative_path, [*overrides, *RESUME, "run.seed=1"])

    assert exit_info.value.code == 2
    usage, error = capsys.readouterr().err.splitlines()
    assert usage.startswith("usage: main")
    assert error.startswith("main: error: run.resume=true") and "run.seed" in error


@pytest.mark.parametrize("missing", ["config.yaml", "meta.json"])
def test_resume_of_a_run_missing_its_config_or_meta_exits_with_one_line_naming_it(
    missing: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module, relative_path, _ = SCRIPTS["ijepa"]
    overrides = [f"run.dir={tmp_path}", "runtime.device=cpu"]
    path = run.start_run(shipped_config(relative_path, overrides), torch.device("cpu"))
    (path / "ckpt.pt").touch()
    (path / missing).unlink()
    monkeypatch.setattr(module, "build", lambda *args: pytest.fail("main() resumed a run it could not check"))

    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, training.main, relative_path, [*overrides, *RESUME])

    assert exit_info.value.code == 2
    usage, error = capsys.readouterr().err.splitlines()
    assert error == f"main: error: run.resume=true found a checkpoint in {path}, but no {missing} to resume with."
