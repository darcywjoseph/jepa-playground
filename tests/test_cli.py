"""Tests of the jepa-playground command."""

import pathlib
import re
import shlex
import subprocess
import sys

import pytest

from jepa_playground import cli
from tests.conftest import IJEPA_CONFIG, TINY_IMAGE_MODEL, VARIANTS, as_overrides


def test_train_runs_a_shipped_config_by_the_name_config_lists(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["jepa-playground"])
    overrides = as_overrides(
        {
            "runtime": {"device": "cpu", "amp": "none"},
            "data": {"data_dir": str(tmp_path / "no-data"), "batch_size": 4, "num_workers": 0, "fake_data": True},
            "model": TINY_IMAGE_MODEL,
            "optimization": {"max_steps": 1},
            "run": {"dir": str(tmp_path / "runs")},
        }
    )

    cli.main(["train", "ijepa/cifar10_IJEPA", *overrides])

    assert capsys.readouterr().out.splitlines()[-1] == f"saved {tmp_path / 'runs' / 'ijepa_cifar10' / 'ckpt.pt'}"


def test_config_lists_every_shipped_config_and_grid_and_prints_the_one_named(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["jepa-playground"])

    cli.main(["config"])
    names = capsys.readouterr().out.split()
    cli.main(["config", "ijepa/cifar10_IJEPA"])

    configs = sorted(f"{path.parts[-3]}/{path.stem}" for path in VARIANTS.glob("*/configs/*.yaml"))
    assert names == [*configs, "ijepa/sweeps/cifar10_lr_regularizer"]
    assert "ijepa/cifar10_IJEPA" in names and "vjepa2/toy_VJEPA2_AC" in names
    assert capsys.readouterr().out == (VARIANTS / IJEPA_CONFIG).read_text()


def test_the_example_grid_expands_to_its_runs_by_name_and_as_a_copy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["jepa-playground"])
    example = "ijepa/sweeps/cifar10_lr_regularizer"

    cli.main(["sweep", example, "--print"])
    printed = capsys.readouterr().out
    cli.main(["config", example])
    pathlib.Path("grid.yaml").write_text(capsys.readouterr().out)
    cli.main(["sweep", "grid.yaml", "--print"])

    assert capsys.readouterr().out == printed
    assert [shlex.split(line) for line in printed.splitlines()] == [
        [
            *("jepa-playground", "train", "ijepa/cifar10_IJEPA"),
            *(f"optimization.lr={lr}", f"loss.regularizer_weight={weight}", "loss.regularizer=sigreg"),
            *("model.projector=mlp", "optimization.epochs=100", f"run.seed={seed}"),
            f"run.name=ijepa_cifar10_regularizer_weight={weight}_lr={lr}_s{seed}",
            *("run.resume=true", "&&", "jepa-playground", "eval"),
            *(f"runs/ijepa_cifar10_regularizer_weight={weight}_lr={lr}_s{seed}", "probe=knn,linear"),
        ]
        for seed in (0, 1, 2)
        for lr in (0.001, 0.0003)
        for weight in (0.005, 0.05)
    ]


def test_help_lists_every_command_apart_from_its_description(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--help"])

    lines = capsys.readouterr().out.splitlines()
    for name, (text, _) in cli.COMMANDS.items():
        assert any(re.fullmatch(rf"  {name} +{re.escape(text)}", line) for line in lines), name


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["train", "missing.yaml"], "jepa-playground train: error: missing.yaml is neither a file nor the name of a"),
        (
            ["sweep", "missing.yaml"],
            "jepa-playground sweep: error: missing.yaml is neither a file nor the name of a shipped grid.",
        ),
        (["results", "missing"], "jepa-playground results: error: [Errno 2] No such file or directory"),
        (
            ["convert", "missing.h5", "x.lance"],
            "jepa-playground convert: error: missing.h5 is not a file",
        ),
        (
            ["collect", "env=pong", "policy=random", "episodes=1", "out=x.lance"],
            "jepa-playground collect: error: unknown environment 'pong'; choose from ['cube', ",
        ),
        (["bench-env", "pong"], "jepa-playground bench-env: error: unknown environment 'pong'; choose from ['cube', "),
        (["config", "nope"], "jepa-playground config: error: no shipped config named 'nope'. Choose one of: ijepa/"),
        (
            ["parts", "nope"],
            "jepa-playground parts: error: no config key named 'nope' picks a part. Choose one of: views.",
        ),
        (["frob"], "jepa-playground: error: argument command: invalid choice: 'frob'"),
    ],
)
def test_a_bad_command_line_stops_with_one_line_naming_the_subcommand(
    args: list[str], error: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["jepa-playground"])

    with pytest.raises(SystemExit) as exit_info:
        cli.main(args)

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1].startswith(error)


def test_the_command_runs_a_method_whose_module_is_in_the_working_directory(tmp_path: pathlib.Path) -> None:
    toy = pathlib.Path(__file__).parent / "toy_method"
    (tmp_path / "mine").mkdir()
    for name in ("__init__.py", "train.py", "config.yaml"):
        (tmp_path / "mine" / name).write_text((toy / name).read_text().replace("tests.toy_method.train", "mine.train"))
    command = [str(pathlib.Path(sys.executable).parent / "jepa-playground"), "train", "mine/config.yaml"]

    trained = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)

    assert trained.stderr == "" and trained.returncode == 0
    assert trained.stdout.splitlines()[-1] == "saved runs/toy/ckpt.pt"
