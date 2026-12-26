"""The sweep command: which runs a grid makes, evaluates, skips and prints, and which grids it refuses."""

import json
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

from jepa_playground import cli, envs, run
from jepa_playground import sweep as sweep_module
from jepa_playground.data.episodes import append_episodes
from jepa_playground.envs import toy_world
from tests.conftest import Crash, read_jsonl
from tests.test_train_smoke import TINY_LEWM_MODEL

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


@pytest.fixture
def in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs the commands of a sweep in this process, which saves the start-up of a new one for each."""

    def run_command(command: list[str]) -> int:
        assert command[:4] == [sys.executable, "-P", "-m", "jepa_playground.cli"]
        try:
            cli.main(command[4:])
        except SystemExit as error:
            if isinstance(error.code, str):
                print(error.code, file=sys.stderr)
                return 1
            return error.code or 0
        return 0

    monkeypatch.setattr(sweep_module, "_run_command", run_command)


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
        (f"{grid()}seed: 1\n", "Unknown grid key seed. Keys at the top level: config, settings, seeds, eval."),
        ("- 1\n", "grid.yaml must hold a mapping with the keys config, settings, seeds, eval."),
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


TWO_BY_TWO = {"config": TOY, "settings": {"optimization.lr": [0.01, 0.001]}, "seeds": [0, 1]}
PROBES = "probe=knn,linear epochs=5"


def started(output: str) -> list[str]:
    """Returns what a sweep printed as it started each step, without its place in the sweep."""

    return [line.partition("] ")[2] for line in output.splitlines() if line.startswith("[")]


def result(name: str, kind: str) -> dict[str, Any]:
    """Returns the result of a run without what differs between two calls of one command."""

    found: dict[str, Any] = json.loads(pathlib.Path("runs", name, f"result-{kind}.json").read_text())
    del found["meta"]["time"], found["meta"]["argv"]
    return found


def table(capfd: pytest.CaptureFixture[str]) -> str:
    capfd.readouterr()
    cli.main(["results", "runs"])
    return capfd.readouterr().out


def checkpoints_written() -> dict[str, int]:
    return {str(path): path.stat().st_mtime_ns for path in pathlib.Path("runs").glob("*/ckpt.pt")}


def test_a_sweep_then_results_gives_the_table_of_evaluating_each_run_by_hand(
    sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    sweep({**TWO_BY_TWO, "eval": [PROBES]})
    assert (
        capfd.readouterr().out.splitlines()[-1] == "4 runs: 4 trained and evaluated, 0 evaluated, 0 skipped, 0 failed"
    )

    swept = table(capfd)
    header, *rows = (line.split() for line in swept.splitlines())
    assert header == ["lr", "kind", "metric", "n", "mean", "std", "±95%"]
    assert {(lr, kind, n) for lr, kind, _, n, *_ in rows} == {
        (lr, kind, "2") for lr in ("0.001", "0.01") for kind in ("knn", "linear")
    }

    found = {(name, kind): result(name, kind) for name in run_names() for kind in ("knn", "linear")}
    for name in run_names():
        for file in pathlib.Path("runs", name).glob("*-*.*"):  # the results and the cached features
            file.unlink()
        cli.main(["eval", f"runs/{name}", *PROBES.split()])
    assert {(name, kind): result(name, kind) for name, kind in found} == found
    assert table(capfd) == swept

    # results made by hand count.
    sweep({**TWO_BY_TWO, "eval": [PROBES]})
    lines = capfd.readouterr().out.splitlines()
    assert started("\n".join(lines)) == [
        f"toy_lr={lr}_s{s} has finished, skipped" for s in (0, 1) for lr in (0.01, 0.001)
    ]


@pytest.mark.skipif(sys.platform == "win32", reason="Ctrl-C reaches a process group by a POSIX signal")
@pytest.mark.usefixtures("in_process")
def test_a_sweep_stopped_during_an_evaluation_goes_on_with_it_and_trains_nothing_again(
    sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    grid = {"config": TOY, "seeds": [0, 1], "eval": ["probe=knn", "probe=linear epochs=5"]}
    sweep(grid)
    uninterrupted = table(capfd)
    shutil.rmtree("runs/toy_s1")

    pathlib.Path("grid.yaml").write_text(yaml.safe_dump(grid))
    command = [sys.executable, "-m", "jepa_playground.cli", "sweep", "grid.yaml"]
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
    )
    try:
        assert process.stdout is not None
        output = ""
        while not output.endswith("[2/2] toy_s1 eval probe=linear epochs=5\n"):
            line = process.stdout.readline()
            assert line
            output += line
        time.sleep(0.5)  # the evaluation has started, and is still importing torch
        os.killpg(process.pid, signal.SIGINT)
        output += process.communicate(timeout=60)[0]
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)

    assert process.returncode == 130 and "Traceback" not in output
    assert output.splitlines()[-1] == (
        "[2/2] toy_s1 eval probe=linear epochs=5 was interrupted. Run the same command again to go on from there."
    )
    assert not pathlib.Path("runs/toy_s1/result-linear.json").exists()

    before = checkpoints_written()
    capfd.readouterr()
    sweep(grid)
    lines = capfd.readouterr().out.splitlines()
    assert started("\n".join(lines)) == ["toy_s0 has finished, skipped", "toy_s1 eval probe=linear epochs=5"]
    assert lines[-1] == "2 runs: 0 trained and evaluated, 1 evaluated, 1 skipped, 0 failed"
    assert checkpoints_written() == before
    assert table(capfd) == uninterrupted


@pytest.mark.usefixtures("in_process")
@pytest.mark.parametrize(
    ("key", "old", "new"), [("data.data_dir", "setA", "setB"), ("data.path", "here/toy.lance", "there/toy.lance")]
)
def test_a_finished_run_that_the_grid_now_gives_other_data_says_what_it_was_trained_on(
    key: str, old: str, new: str, sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    config = yaml.safe_load(pathlib.Path(TOY).read_text())
    config["data"][key.partition(".")[2]] = ""
    pathlib.Path("base.yaml").write_text(yaml.safe_dump(config))
    grid = {"config": "base.yaml", "settings": {key: [old]}, "seeds": [0]}
    sweep(grid)
    sweep(grid)
    assert started(capfd.readouterr().out)[-1:] == ["toy_s0 has finished, skipped"]

    sweep({**grid, "settings": {key: [new]}})
    trained_on = f"toy_s0 was trained with {key}={old}, not {new}"
    assert started(capfd.readouterr().out) == [trained_on, "toy_s0 has finished, skipped"]

    # its evaluation is of the old data too.
    sweep({**grid, "settings": {key: [new]}, "eval": ["probe=knn"]})
    assert started(capfd.readouterr().out) == [trained_on, "toy_s0 eval probe=knn"]


@pytest.mark.usefixtures("in_process")
def test_an_evaluation_whose_arguments_change_in_the_grid_runs_again_and_replaces_its_old_result(
    sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    grid = {"config": TOY, "seeds": [0, 1]}
    sweep({**grid, "eval": ["probe=knn k=20"]})
    before = checkpoints_written()

    # the default of k is 20, so this asks for the same.
    sweep({**grid, "eval": ["probe=knn"]})
    assert started(capfd.readouterr().out)[-2:] == [f"toy_s{seed} has finished, skipped" for seed in (0, 1)]

    for changed in ("probe=knn k=3", "probe=knn k=3 temperature=0.5"):
        sweep({**grid, "eval": [changed]})
        assert started(capfd.readouterr().out) == [f"toy_s{seed} eval {changed}" for seed in (0, 1)]
    assert [result(f"toy_s{seed}", "knn")["data"]["k"] for seed in (0, 1)] == [3, 3]
    assert checkpoints_written() == before
    (_, row) = table(capfd).splitlines()
    assert row.split()[:4] == ["toy", "knn", "accuracy", "2"]


@pytest.mark.usefixtures("in_process")
def test_a_result_from_before_the_run_was_trained_to_its_end_does_not_count(
    sweep: Sweep, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    grid = {"config": TOY, "seeds": [0], "eval": ["probe=knn"]}
    sweep(grid, "--print")
    train, evaluate = (shlex.split(command)[1:] for command in capfd.readouterr().out.split(" && "))
    log = run.log

    def crashing_log(path: pathlib.Path, record: dict[str, Any]) -> None:
        if record["step"] == 12:  # halfway through the second epoch
            raise Crash
        log(path, record)

    with monkeypatch.context() as patch, pytest.raises(Crash):
        patch.setattr(run, "log", crashing_log)
        cli.main(train)
    cli.main(evaluate)
    cli.main(train)
    capfd.readouterr()

    sweep(grid)

    assert started(capfd.readouterr().out) == ["toy_s0 eval probe=knn"]
    assert result("toy_s0", "knn")["data"]["checkpoint_step"] == 16


@pytest.mark.usefixtures("in_process")
@pytest.mark.parametrize("by_hand", [False, True], ids=["sweep", "by-hand"])
def test_a_run_trained_again_in_place_is_evaluated_again(
    by_hand: bool, sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    old, new = ({"config": TOY, "settings": {"optimization.lr": [lr]}, "seeds": [0]} for lr in (0.01, 0.001))
    sweep({**old, "eval": ["probe=knn"]})
    pathlib.Path("runs/toy_s0/ckpt.pt").unlink()
    if by_hand:
        cli.main(["train", TOY, "optimization.lr=0.001", "run.name=toy_s0", "run.resume=true"])
    else:
        sweep(new)
    assert not list(pathlib.Path("runs/toy_s0").glob("result-*.json"))
    capfd.readouterr()

    sweep({**new, "eval": ["probe=knn"]})

    assert started(capfd.readouterr().out) == ["toy_s0 eval probe=knn"]
    assert result("toy_s0", "knn")["config"]["optimization"]["lr"] == 0.001


@pytest.mark.usefixtures("in_process")
def test_a_result_copied_from_a_run_of_another_config_does_not_count(
    sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    old, new = ({"config": TOY, "settings": {"optimization.lr": [lr]}, "seeds": [0]} for lr in (0.01, 0.001))
    file = pathlib.Path("runs/toy_s0/result-knn.json")
    sweep({**old, "eval": ["probe=knn"]})
    copied = file.read_text()
    shutil.rmtree("runs")
    sweep(new)
    file.write_text(copied)
    capfd.readouterr()

    sweep({**new, "eval": ["probe=knn"]})

    assert started(capfd.readouterr().out) == ["toy_s0 eval probe=knn"]
    assert result("toy_s0", "knn")["config"]["optimization"]["lr"] == 0.001


@pytest.mark.usefixtures("in_process")
@pytest.mark.parametrize("text", ['{"schema": "jepa.res', "", "{}", "[]", '{"data": null, "meta": null}'])
def test_a_result_that_cannot_be_read_is_made_again(text: str, sweep: Sweep, capfd: pytest.CaptureFixture[str]) -> None:
    grid = {"config": TOY, "seeds": [0], "eval": ["probe=knn"]}
    sweep(grid)
    expected = result("toy_s0", "knn")
    pathlib.Path("runs/toy_s0/result-knn.json").write_text(text)
    capfd.readouterr()

    sweep(grid)

    assert started(capfd.readouterr().out) == ["toy_s0 eval probe=knn"]
    assert result("toy_s0", "knn") == expected


@pytest.mark.usefixtures("in_process")
def test_a_finished_run_without_the_snapshots_asked_for_is_told_how_to_get_them(
    sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    config = {**yaml.safe_load(pathlib.Path(TOY).read_text()), "logging": {"snapshot_every": None}}
    pathlib.Path("base.yaml").write_text(yaml.safe_dump(config))
    sweep({"config": "base.yaml", "seeds": [0]})
    grid = {"settings": {"logging.snapshot_every": [1]}, "eval": ["probe=knn checkpoint=all"]}

    with pytest.raises(SystemExit):
        sweep({"config": "base.yaml", "seeds": [0], **grid})
    error = capfd.readouterr().err
    assert "A finished run does not train again, so delete runs/toy_s0 first." in error

    shutil.rmtree("runs/toy_s0")
    sweep({"config": "base.yaml", "seeds": [0], **grid})
    assert len(list(pathlib.Path("runs/toy_s0").glob("snapshots/*/result-knn.json"))) == 2


@pytest.mark.usefixtures("in_process")
def test_a_failed_evaluation_does_not_stop_the_sweep_but_the_command_ends_in_error(
    sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    failing = "probe=linear val_fraction=0"  # refused only once the features are there
    for trained_and_evaluated in (True, False):
        with pytest.raises(SystemExit) as exit_info:
            sweep({"config": TOY, "seeds": [0, 1], "eval": [failing, "probe=knn"]})

        named = ", ".join(f"toy_s{seed} eval {failing}" for seed in (0, 1))
        assert exit_info.value.code == f"jepa-playground sweep: these runs failed: {named}"
        out = capfd.readouterr().out
        assert f"[1/2] toy_s0 eval {failing} failed" in out.splitlines()
        assert out.splitlines()[-1] == "2 runs: 0 trained and evaluated, 0 evaluated, 0 skipped, 2 failed"
        assert ("[1/2] toy_s0" in out.splitlines()) == trained_and_evaluated
        assert ("toy_s1 eval probe=knn" in started(out)) == trained_and_evaluated
    assert {path.name for path in pathlib.Path("runs").glob("*/result-*.json")} == {"result-knn.json"}


@pytest.mark.usefixtures("in_process")
def test_a_snapshot_that_cannot_be_read_does_not_stop_the_sweep(
    sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    config = {**yaml.safe_load(pathlib.Path(TOY).read_text()), "logging": {"snapshot_every": 1}}
    pathlib.Path("base.yaml").write_text(yaml.safe_dump(config))
    evaluation = "probe=knn checkpoint=all"
    grid = {"config": "base.yaml", "seeds": [0, 1], "eval": [evaluation]}
    sweep({**grid, "seeds": [0]})
    snapshot = pathlib.Path("runs/toy_s0/snapshots/00000008.pt")
    whole = snapshot.read_bytes()
    snapshot.write_bytes(whole[: len(whole) // 2])

    for others in (
        "1 trained and evaluated, 0 evaluated, 0 skipped",
        "0 trained and evaluated, 0 evaluated, 1 skipped",
    ):
        with pytest.raises(SystemExit) as exit_info:
            sweep(grid)
        assert exit_info.value.code == f"jepa-playground sweep: these runs failed: toy_s0 eval {evaluation}"
        captured = capfd.readouterr()
        assert "these snapshots failed:\n  step 8: " in captured.err
        assert captured.out.splitlines()[-1] == f"2 runs: {others}, 1 failed"

    snapshot.write_bytes(whole)
    sweep(grid)
    assert started(capfd.readouterr().out) == [f"toy_s0 eval {evaluation}", "toy_s1 has finished, skipped"]


def test_the_evaluations_of_a_run_are_printed_on_its_line(sweep: Sweep, capfd: pytest.CaptureFixture[str]) -> None:
    grid = {"config": IJEPA, "settings": {"logging.snapshot_every": [10], "run.dir": ["my runs"]}, "seeds": [0, 1]}
    sweep(grid, "--print")
    training = capfd.readouterr().out.splitlines()

    sweep({**grid, "eval": ["", "probe=knn k=5 checkpoint=all --device cuda"]}, "--print")

    assert capfd.readouterr().out.splitlines() == [
        f"{line} && jepa-playground eval {path} "
        f"&& jepa-playground eval {path} probe=knn k=5 checkpoint=all --device cuda"
        for line, path in zip(training, ("'my runs/ijepa_cifar10_s0'", "'my runs/ijepa_cifar10_s1'"), strict=True)
    ]


@pytest.mark.parametrize("flags", [[], ["--print"]], ids=["train", "print"])
@pytest.mark.parametrize(
    ("evaluations", "error"),
    [
        ("probe=knn", "eval is 'probe=knn' in the grid, but it takes a list of what to write after `jepa-playground "),
        ([{"probe": "knn"}], "eval is [{'probe': 'knn'}] in the grid, but it takes a list "),
        (["probe=svm"], "eval has 'probe=svm' in the grid, which cannot be run: task is 'probe=svm'; use probe= with "),
        (["probe=knn", "plann"], "eval has 'plann' in the grid, which cannot be run: task is 'plann'; use probe= "),
        (["probe=knn epochs=5"], "eval has 'probe=knn epochs=5' in the grid, which cannot be run: probe=knn has no "),
        (["probe=knn k=many"], "eval has 'probe=knn k=many' in the grid, which cannot be run: k is 20 (int) "),
        (["probe=knn --device tpu"], "eval has 'probe=knn --device tpu' in the grid, which cannot be run: argument "),
        (["probe=knn --fast"], "eval has 'probe=knn --fast' in the grid, which cannot be run: unrecognized arguments"),
        (["probe=knn 'k=5"], 'eval has "probe=knn \'k=5" in the grid, which cannot be run: No closing quotation'),
        (["plan episodes=5"], "eval has 'plan episodes=5' in the grid, which cannot be run: variant "),
        (
            ["probe=knn checkpoint=all"],
            "eval has 'probe=knn checkpoint=all' in the grid, which cannot be run: the runs ",
        ),
        (["probe=knn checkpoint=last"], "eval has 'probe=knn checkpoint=last' in the grid, which cannot be run: check"),
        (["probe=knn phase=x"], "eval has 'probe=knn phase=x' in the grid, which cannot be run: phase=x chooses "),
        (
            ["probe=knn", "probe=knn,linear k=5"],
            "eval has 'probe=knn,linear k=5' in the grid, which cannot be run: its knn result would replace the one of "
            "'probe=knn'.",
        ),
    ],
)
def test_an_evaluation_that_cannot_be_run_is_refused_before_any_run_starts(
    evaluations: Any, error: str, flags: list[str], sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        sweep({"config": TOY, "seeds": [0], "eval": evaluations}, *flags)

    assert exit_info.value.code == 2
    captured = capfd.readouterr()
    assert captured.err.splitlines()[-1].startswith(f"jepa-playground sweep: error: {error}")
    assert captured.out == "" and not pathlib.Path("runs").exists()


@pytest.mark.parametrize(
    ("config", "settings", "evaluation", "error"),
    [
        ("lewm/pusht_LeWM", {}, "plan horizon=2", "receding_horizon is 5; use 1 to horizon, 2."),
        (
            "lewm/pusht_LeWM",
            {"model.predictor": ["causal_adaln", "none"]},
            "plan",
            "model.predictor is 'none', which reads no actions, so every plan costs the same ",
        ),
        ("lewm/pusht_LeWM", {}, "rollout samples=5", "Unknown config key samples. Keys at the top level: horizon, "),
        ("lewm/pusht_LeWM", {}, "probe=knn", "variant 'lewm' has no feature extraction"),
        ("lewm/pusht_LeWM", {"data.path": ["mine.lance"]}, "plan", "the run's config does not name its environment; "),
        (
            "vjepa2/kinetics400_VJEPA2",
            {"logging.snapshot_every": [1]},
            "probe=knn checkpoint=all phase=warmup",
            "phase is 'warmup', and the phases of the config are: pretrain, cooldown.",
        ),
        (IJEPA, {}, "probe=knn checkpoint=8", "the runs keep no snapshots. Add logging.snapshot_every: [1] to the "),
        (
            IJEPA,
            {"logging.snapshot_every": [1], "optimization.max_steps": [10]},
            "probe=knn checkpoint=11",
            "checkpoint is 11, but max_steps stops the runs at step 10.",
        ),
        (
            "vjepa2/kinetics400_VJEPA2",
            {"logging.snapshot_every": [1], "phases.pretrain.max_steps": [5], "phases.cooldown.max_steps": [9]},
            "probe=knn checkpoint=6 phase=pretrain",
            "checkpoint is 6, but max_steps stops the runs at step 5.",
        ),
        (
            "vjepa2/kinetics400_VJEPA2",
            {"logging.snapshot_every": [1], "phases.pretrain.max_steps": [5], "phases.cooldown.max_steps": [9]},
            "probe=knn checkpoint=10",
            "checkpoint is 10, but max_steps stops the runs at step 9.",
        ),
    ],
)
def test_an_evaluation_that_does_not_fit_the_config_is_refused(
    config: str,
    settings: dict[str, Any],
    evaluation: str,
    error: str,
    sweep: Sweep,
    capfd: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        sweep({"config": config, "settings": settings, "seeds": [0], "eval": [evaluation]}, "--print")

    assert f"which cannot be run: {error}" in capfd.readouterr().err.splitlines()[-1]


@pytest.mark.parametrize(
    ("settings", "checkpoint"),
    [
        ({"phases.pretrain.max_steps": [5], "phases.cooldown.max_steps": [9]}, "checkpoint=9"),
        ({"phases.pretrain.max_steps": [5]}, "checkpoint=99999"),
        ({"phases.pretrain.max_steps": [5]}, "checkpoint=all"),
    ],
    ids=["last-step", "a-phase-without-max_steps", "all"],
)
def test_a_step_that_a_run_may_reach_is_not_refused(
    settings: dict[str, Any], checkpoint: str, sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    settings = {"logging.snapshot_every": [1], **settings}
    evaluation = f"probe=knn {checkpoint}"
    sweep({"config": "vjepa2/kinetics400_VJEPA2", "settings": settings, "seeds": [0], "eval": [evaluation]}, "--print")

    assert capfd.readouterr().out.endswith(f" {evaluation}\n")


def test_two_spellings_of_a_step_are_one_checkpoint(sweep: Sweep, capfd: pytest.CaptureFixture[str]) -> None:
    settings = {"logging.snapshot_every": [1]}
    evaluations = ["probe=knn checkpoint=8", "probe=knn k=5 checkpoint=08"]

    with pytest.raises(SystemExit):
        sweep({"config": IJEPA, "settings": settings, "seeds": [0], "eval": evaluations}, "--print")

    error = "its knn result would replace the one of 'probe=knn checkpoint=8'."
    assert error in capfd.readouterr().err.splitlines()[-1]


def test_planning_without_its_extra_is_refused_before_any_run_starts(
    sweep: Sweep, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(sys.modules, envs.ENVS["pusht"].module, raising=False)
    monkeypatch.setitem(sys.modules, "pymunk", None)
    settings = {"runtime.device": ["cpu"], "data.fake_data": [True]}
    grid = {"config": "lewm/pusht_LeWM", "settings": settings, "seeds": [0], "eval": ["rollout", "plan env=pusht"]}

    with pytest.raises(SystemExit) as exit_info:
        sweep(grid)

    assert exit_info.value.code == 2
    captured = capfd.readouterr()
    assert captured.err.splitlines()[-1] == (
        "jepa-playground sweep: error: eval has 'plan env=pusht' in the grid, which cannot be run: "
        'pusht needs the envs extra: pip install "jepa-playground[envs]"'
    )
    assert captured.out == "" and not pathlib.Path("runs").exists()

    sweep(grid, "--print")  # another machine may have it
    assert " plan env=pusht" in capfd.readouterr().out


@pytest.mark.usefixtures("in_process")
def test_a_sweep_of_a_world_model_plans_with_each_run_and_its_snapshots(
    sweep: Sweep, capfd: pytest.CaptureFixture[str]
) -> None:
    append_episodes(pathlib.Path("toy.lance"), toy_world.episodes(20, 32, seed=1))
    settings = {
        **{"runtime.device": "cpu", "runtime.amp": "none", "optimization.epochs": 2, "logging.snapshot_every": 1},
        **{"data.path": "toy.lance", "data.frameskip": 1, "data.batch_size": 64, "data.num_workers": 0},
        **{f"model.{key}": value for key, value in TINY_LEWM_MODEL.items()},
        **{"model.image_size": 64, "model.patch_size": 16},
    }
    grid = {
        "config": "lewm/pusht_LeWM",
        "settings": {**{key: [value] for key, value in settings.items()}, "optimization.lr": [1e-3, 1e-4]},
        "seeds": [0],
    }
    small = "episodes=4 horizon=2 receding_horizon=2 goal_offset_steps=8 eval_budget=4 samples=8 topk=2 iterations=1"
    plan = f"plan {small} --device cpu"
    analysis = "analysis episodes=6 test_fraction=0.34 goal_offset=4 horizons=1 --device cpu"
    evaluations = [plan, f"{plan} checkpoint=all", analysis]

    sweep({**grid, "eval": evaluations})
    assert (
        capfd.readouterr().out.splitlines()[-1] == "2 runs: 2 trained and evaluated, 0 evaluated, 0 skipped, 0 failed"
    )
    planned = [line.split()[:4] for line in table(capfd).splitlines() if " success_rate " in line]
    assert planned == [["0.0001", "plan", "success_rate", "1"], ["0.001", "plan", "success_rate", "1"]]
    for name in run_names():
        assert len(list(pathlib.Path("runs", name).glob("snapshots/*/result-plan.json"))) == 2

    sweep({**grid, "eval": evaluations})
    assert (
        capfd.readouterr().out.splitlines()[-1] == "2 runs: 0 trained and evaluated, 0 evaluated, 2 skipped, 0 failed"
    )

    # stride is null unless it is given, but the result holds the number used either way.
    for asked in (f"{analysis} stride=2", analysis):
        sweep({**grid, "eval": [plan, asked]})
        assert started(capfd.readouterr().out) == [f"{name} eval {asked}" for name in reversed(run_names())]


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
        sweep({**cuda, "settings": {"loss.sigreg_num_slices": [8]}}, "--print")
    assert capfd.readouterr().out == ""
