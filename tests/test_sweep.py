"""The sweep command: which runs a grid makes, skips and prints, and which grids it refuses."""

import os
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest
import torch
import yaml

from jepa_playground import cli, run
from tests.conftest import Crash, read_jsonl

ROOT = pathlib.Path(__file__).parents[1]
TOY = str(ROOT / "tests" / "toy_method" / "config.yaml")
IJEPA = "ijepa/cifar10_IJEPA"
AC = "vjepa2/toy_VJEPA2_AC"

Sweep = Callable[..., None]


@pytest.fixture
def sweep(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Sweep:
    """Runs `jepa-playground sweep` on a grid in a new working directory."""

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["jepa-playground"])
    monkeypatch.setenv("PYTHONPATH", str(ROOT))  # the training processes import tests.toy_method

    def command(grid: Any, *flags: str) -> None:
        pathlib.Path("grid.yaml").write_text(grid if isinstance(grid, str) else yaml.safe_dump(grid, sort_keys=False))
        cli.main(["sweep", "grid.yaml", *flags])

    return command


def run_names() -> list[str]:
    return sorted(path.parent.name for path in pathlib.Path("runs").glob("*/ckpt.pt"))


def printed_names(output: str) -> list[str]:
    return re.findall(r" run\.name=(\S+) ", output)


def test_a_sweep_trains_each_combination_once_and_again_only_what_is_missing(
    sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    grid = {"config": TOY, "settings": {"optimization.lr": [0.01, 0.001], "model.embedding_dimension": [3]}}
    names = [f"toy_lr={lr}_s{seed}" for seed in (0, 1) for lr in (0.01, 0.001)]

    sweep({**grid, "seeds": [0]})
    assert capfd.readouterr().out.splitlines()[-1] == "2 runs: 2 trained, 0 skipped, 0 failed"

    sweep({**grid, "seeds": [0, 1]})
    assert capfd.readouterr().out.splitlines()[-1] == "4 runs: 2 trained, 2 skipped, 0 failed"
    assert run_names() == sorted(names)
    for name in names:
        config = yaml.safe_load(pathlib.Path("runs", name, "config.yaml").read_text())
        assert (f"toy_lr={config['optimization']['lr']}_s{config['run']['seed']}") == name
        assert config["model"]["embedding_dimension"] == 3

    shutil.rmtree(pathlib.Path("runs", names[1]))
    sweep({**grid, "seeds": [0, 1]})
    lines = capfd.readouterr().out.splitlines()
    assert [line for line in lines if line.startswith("[")] == [
        f"[1/4] {names[0]} has finished, skipped",
        f"[2/4] {names[1]}",
        f"[3/4] {names[2]} has finished, skipped",
        f"[4/4] {names[3]} has finished, skipped",
    ]
    assert run_names() == sorted(names)


def test_a_printed_command_trains_the_run_of_the_sweep_and_the_sweep_goes_on_from_where_it_stopped(
    sweep: Sweep, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    grid = {"config": TOY, "settings": {"optimization.lr": [0.01, 0.001]}, "seeds": [3]}
    sweep(grid, "--print")
    commands = [shlex.split(line) for line in capfd.readouterr().out.splitlines()]
    assert [command[:2] for command in commands] == [["jepa-playground", "train"]] * 2
    assert not pathlib.Path("runs").exists()

    log = run.log

    def crashing_log(path: pathlib.Path, record: dict[str, Any]) -> None:
        if record["step"] == 12:  # halfway through the second epoch
            raise Crash
        log(path, record)

    with monkeypatch.context() as patch, pytest.raises(Crash):
        patch.setattr(run, "log", crashing_log)
        cli.main(commands[0][1:])
    sweep(grid)
    assert capfd.readouterr().out.splitlines()[-1] == "2 runs: 2 trained, 0 skipped, 0 failed"
    swept = tmp_path / "runs"

    (tmp_path / "other_machine").mkdir()
    monkeypatch.chdir(tmp_path / "other_machine")
    for command in commands:
        cli.main(command[1:])

    assert len(run_names()) == 2
    for name in run_names():
        by_hand = pathlib.Path("runs", name)
        assert read_jsonl(by_hand / "metrics.jsonl") == read_jsonl(swept / name / "metrics.jsonl")
        assert (by_hand / "config.yaml").read_text() == (swept / name / "config.yaml").read_text()
        weights, expected = (torch.load(path / "ckpt.pt")["model"] for path in (by_hand, swept / name))
        assert all(torch.equal(weights[key], expected[key]) for key in expected)


def test_a_failed_run_does_not_stop_the_sweep_but_the_command_ends_in_error(
    sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        sweep({"config": TOY, "settings": {"optimization.lr": [1e30, 0.01]}, "seeds": [0]})

    assert exit_info.value.code == "jepa-playground sweep: these runs failed: toy_lr=1e+30_s0"
    captured = capfd.readouterr()
    assert "[1/2] toy_lr=1e+30_s0 failed" in captured.out.splitlines()
    assert captured.out.splitlines()[-1] == "2 runs: 1 trained, 0 skipped, 1 failed"
    assert "training stopped" in captured.err
    assert "toy_lr=0.01_s0" in run_names()


@pytest.mark.parametrize(
    ("config", "settings", "names"),
    [
        (IJEPA, {}, ["ijepa_cifar10_s0"]),
        (IJEPA, {"model.depth": [4]}, ["ijepa_cifar10_s0"]),
        (IJEPA, {"model.depth": [4, 6.0]}, ["ijepa_cifar10_depth=4_s0", "ijepa_cifar10_depth=6_s0"]),
        (
            IJEPA,
            {"optimization.ema": [[0.996, 1.0], [0.99, 1]], "optimization.max_steps": [None]},
            ["ijepa_cifar10_ema=0.996-1.0_s0", "ijepa_cifar10_ema=0.99-1.0_s0"],
        ),
        (
            IJEPA,
            {"optimization.max_steps": [None, 10], "data.data_dir": ["data/a b"]},
            ["ijepa_cifar10_max_steps=null_s0", "ijepa_cifar10_max_steps=10_s0"],
        ),
        (
            "vjepa2/kinetics400_VJEPA2",
            {"phases.pretrain.epochs": [5, 6], "phases.cooldown.epochs": [1, 2]},
            [f"vjepa2_kinetics400_cooldown.epochs={c}_pretrain.epochs={p}_s0" for p in (5, 6) for c in (1, 2)],
        ),
        (
            "vjepa2/kinetics400_VJEPA2",
            {"phases.cooldown.epochs": [1, 2]},
            [f"vjepa2_kinetics400_cooldown.epochs={c}_s0" for c in (1, 2)],
        ),
        (
            "lewm/pusht_LeWM",
            {"data.path": ["data/pusht.lance", "/disk/other.h5"]},
            ["lewm_pusht_path=pusht_s0", "lewm_pusht_path=other_s0"],
        ),
    ],
    ids=["seeds-only", "one-value", "int", "list", "null", "same-last-part", "one-of-same-last-part", "dataset"],
)
def test_a_run_is_named_after_the_settings_that_vary_and_its_seed(
    config: str, settings: dict[str, Any], names: list[str], sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    sweep({"config": config, "settings": settings, "seeds": [0]}, "--print")

    assert printed_names(capfd.readouterr().out) == names


def test_the_order_of_the_settings_does_not_change_the_names(sweep: Sweep, capfd: pytest.CaptureFixture[str]) -> None:
    settings = {"model.depth": [4, 6], "optimization.lr": [1e-3, 1e-5]}
    names = []
    for ordered in (settings, dict(reversed(settings.items()))):
        sweep({"config": IJEPA, "settings": ordered, "seeds": [0, 1]}, "--print")
        names.append(printed_names(capfd.readouterr().out))

    assert set(names[0]) == set(names[1]) and len(set(names[0])) == 8


def grid(settings: str = "{}", seeds: str = "[0]", config: str = IJEPA) -> str:
    return f"config: {config}\nsettings: {settings}\nseeds: {seeds}\n"


@pytest.mark.parametrize(
    ("text", "error"),
    [
        (grid("{model.dept: [4, 6]}"), "Unknown config key model.dept. Keys under model: "),
        (grid("{model.depth: [4, deep]}"), "model.depth is 6 (int) in the config, so it cannot be set to 'deep'"),
        (grid("{model.depth: []}"), "model.depth is an empty list"),
        (grid("{model.depth: 4}"), "model.depth is 4 in the grid, but it takes a list of values, e.g. [4]."),
        (grid("{model: {depth: [4]}}"), "model is a section. Write its keys with dots, e.g. model.depth."),
        (grid("{model.depth: [4, 6, 4.0]}"), "model.depth has two values that would give the same run name, 4: "),
        (grid("{data.data_dir: [Data, data]}"), "data.data_dir has two values that would give the same run name"),
        (grid("{loss.regularizer_weight: [0.1]}"), "loss.regularizer_weight is only used when loss.regularizer is "),
        (grid("{model.num_heads: [3, 5]}"), "model.num_heads is 5, which does not divide"),
        (grid("{data.dataset: [cifar10, mnist]}"), "data.dataset is 'mnist'"),
        (grid("{data.data_dir=x: [y]}"), "data.data_dir=x is not a config key. Write its values in a list, e.g. "),
        (grid("{run.seed: [0, 1]}"), "run.seed cannot be in the grid's settings"),
        (grid(seeds="[]"), "seeds is an empty list"),
        (grid(seeds="[1, 1]"), "seeds has two values that would give the same run name, 1: [1, 1]."),
        (grid(config="nope"), "nope is neither a file nor the name of a shipped config."),
        (grid("[model.depth]"), "settings must map each config key to a list of values"),
        (f"config: {IJEPA}\n", "Missing grid key seeds."),
        (f"{grid()}seed: 1\n", "Unknown grid key seed. Keys at the top level: config, settings, seeds."),
        ("- 1\n", "grid.yaml must hold a mapping with the keys config, settings, seeds."),
        ("config: [\n", "grid.yaml is not valid YAML: "),
    ],
)
def test_a_bad_grid_is_refused_with_one_line_before_any_run_starts(
    text: str, error: str, sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        sweep(text)

    assert exit_info.value.code == 2
    assert capfd.readouterr().err.splitlines()[-1].startswith(f"jepa-playground sweep: error: {error}")
    assert not pathlib.Path("runs").exists()


@pytest.mark.parametrize("flags", [[], ["--print"]], ids=["train", "print"])
@pytest.mark.parametrize("seed", [-1, 2**32])
def test_a_seed_no_run_can_train_with_is_refused_before_any_run_starts(
    seed: int, flags: list[str], sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        sweep({"config": TOY, "seeds": [0, seed]}, *flags)

    assert exit_info.value.code == 2
    captured = capfd.readouterr()
    error = f"jepa-playground sweep: error: run.seed is {seed}. Set it from 0 to 4294967295."
    assert captured.err.splitlines()[-1] == error
    assert captured.out == "" and not pathlib.Path("runs").exists()


@pytest.mark.parametrize("flags", [[], ["--print"]], ids=["train", "print"])
def test_a_diagnostics_interval_below_one_is_refused_before_any_run_starts(
    flags: list[str], sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        settings = {"encoder_checkpoint": [None], "logging.diagnostics_every": [50, 0]}
        sweep({"config": AC, "settings": settings, "seeds": [0]}, *flags)

    assert exit_info.value.code == 2
    captured = capfd.readouterr()
    assert "error: logging.diagnostics_every is 0. Set it " in captured.err.splitlines()[-1]
    assert captured.out == "" and not pathlib.Path("runs").exists()


@pytest.mark.parametrize("flags", [[], ["--print"]], ids=["train", "print"])
def test_a_grid_over_a_setting_the_checkpoint_replaces_is_refused_before_any_run_starts(
    flags: list[str], sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    torch.save({"config": {"model": {"depth": 1}}}, "encoder.pt")
    settings = {"encoder_checkpoint": ["encoder.pt"], "runtime.device": ["cpu"]}

    with pytest.raises(SystemExit) as exit_info:
        sweep({"config": AC, "settings": {**settings, "model.depth": [1, 2]}, "seeds": [0]}, *flags)
    assert exit_info.value.code == 2
    captured = capfd.readouterr()
    assert captured.err.splitlines()[-1].startswith(
        "jepa-playground sweep: error: model.depth is 2 in the grid, but vjepa2_ac replaces it with 1, "
    )
    assert captured.out == "" and not pathlib.Path("runs").exists()

    sweep({"config": AC, "settings": {**settings, "model.predictor_depth": [1, 2]}, "seeds": [0]}, "--print")
    assert len(printed_names(capfd.readouterr().out)) == 2


def test_no_command_is_printed_when_the_checkpoint_that_may_replace_a_setting_is_not_here(
    sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    settings = {"encoder_checkpoint": ["elsewhere.pt"], "model.depth": [1, 2]}

    with pytest.raises(SystemExit) as exit_info:
        sweep({"config": AC, "settings": settings, "seeds": [0]}, "--print")

    assert exit_info.value.code == 2
    captured = capfd.readouterr()
    assert "error: encoder_checkpoint is 'elsewhere.pt', which is not a file." in captured.err.splitlines()[-1]
    assert captured.out == ""


def test_an_edit_of_the_config_file_during_a_sweep_does_not_reach_its_later_runs(sweep: Sweep) -> None:
    base = pathlib.Path("base.yaml")
    text = pathlib.Path(TOY).read_text()
    base.write_text(text)
    edited = threading.Event()

    def edit_once_the_first_run_has_started() -> None:
        while not pathlib.Path("runs/toy_lr=0.01_s0/config.yaml").exists():
            time.sleep(0.01)
        base.write_text(text.replace("weight_decay: 0.0", "weight_decay: 0.7"))
        edited.set()

    threading.Thread(target=edit_once_the_first_run_has_started, daemon=True).start()
    sweep({"config": "base.yaml", "settings": {"optimization.lr": [0.01, 0.001]}, "seeds": [0]})

    assert edited.is_set() and "weight_decay: 0.7" in base.read_text()
    configs = [yaml.safe_load(path.read_text()) for path in pathlib.Path("runs").glob("*/config.yaml")]
    assert [config["optimization"]["weight_decay"] for config in configs] == [0.0, 0.0]


@pytest.mark.skipif(sys.platform == "win32", reason="Ctrl-C reaches a process group by a POSIX signal")
def test_ctrl_c_stops_the_sweep_with_one_line_that_names_the_run(sweep: Sweep) -> None:
    grid = {"config": TOY, "settings": {"optimization.epochs": [10**6]}, "seeds": [0, 1]}
    pathlib.Path("grid.yaml").write_text(yaml.safe_dump(grid))
    command = [sys.executable, "-m", "jepa_playground.cli", "sweep", "grid.yaml"]
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
    )
    try:
        while not pathlib.Path("runs/toy_s0/ckpt.pt").exists():
            assert process.poll() is None
            time.sleep(0.05)
        os.killpg(process.pid, signal.SIGINT)
        output, _ = process.communicate(timeout=60)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)

    assert process.returncode == 130
    assert output.splitlines()[-1] == "[1/2] toy_s0 was interrupted. Run the same command again to go on from there."
    assert "Traceback" not in output
    assert run_names() == ["toy_s0"]


def test_a_sweep_refuses_the_runs_of_a_grid_whose_other_settings_have_changed(
    sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    sweep({"config": TOY, "seeds": [0]})

    with pytest.raises(SystemExit) as exit_info:
        sweep({"config": TOY, "settings": {"optimization.epochs": [3]}, "seeds": [0, 1]})

    assert exit_info.value.code == 2
    assert "optimization.epochs differs" in capfd.readouterr().err.splitlines()[-1]
    assert run_names() == ["toy_s0"]


def test_commands_are_printed_for_a_device_this_machine_does_not_have(
    sweep: Sweep, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cuda = {"config": IJEPA, "settings": {"runtime.device": ["cuda"]}, "seeds": [0]}

    sweep(cuda, "--print")
    assert printed_names(capfd.readouterr().out) == ["ijepa_cifar10_s0"]

    with pytest.raises(SystemExit):
        sweep(cuda)
    assert "runtime.device is 'cuda', which is not available here" in capfd.readouterr().err

    with pytest.raises(SystemExit):
        sweep({**cuda, "settings": {"loss.sigreg_projections": [8]}}, "--print")
    assert capfd.readouterr().out == ""
