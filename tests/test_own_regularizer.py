"""A regulariser of your own, with an argument of its own, in each method that takes one."""

import inspect
import pathlib
import subprocess
import sys
from typing import Any

import pytest
import torch
import yaml
from torch.nn import functional as F

from jepa_playground import cli, components, new
from jepa_playground.config import load_config, shipped_configs
from tests.conftest import TINY_IMAGE_MODEL, VARIANTS, as_overrides, read_jsonl
from tests.test_bench import TINY
from tests.test_sweep import in_process  # noqa: F401

METHODS = [variant for variant, (_, config) in shipped_configs().items() if "regularizer" in config["loss"]]


def hinge_std(embeddings: torch.Tensor, step: int, margin: float = 1.0) -> torch.Tensor:
    """Penalises a standard deviation over the batch below margin."""

    return F.relu(margin - embeddings.float().std(dim=0)).mean()


@pytest.fixture(autouse=True)
def command_line(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Registers hinge_std and runs in an empty directory."""

    monkeypatch.setitem(components.REGULARIZERS, "hinge_std", hinge_std)
    monkeypatch.setattr(sys, "argv", ["jepa-playground"])
    monkeypatch.chdir(tmp_path)


def tiny(variant: str) -> tuple[str, list[str]]:
    """Returns the shipped config of a variant and the overrides that train it for one step on fake data."""

    path, values = TINY[variant]
    config = shipped_configs()[variant][1]
    one_step = {"max_steps": 1}
    steps = {"phases": dict.fromkeys(config["phases"], one_step)} if "phases" in config else {"optimization": one_step}
    fast = {"runtime": {"device": "cpu"}, "data": {"fake_data": True}, "logging": {"log_every": 1}}
    return str(VARIANTS / path), [entry for each in (values, steps, fast) for entry in as_overrides(each)]


def logged(name: str, term: str = "loss") -> list[float]:
    """Returns the values of term that the run called name logged."""

    return [record[term] for record in read_jsonl(pathlib.Path("runs", name, "metrics.jsonl")) if term in record]


def saved(name: str) -> dict[str, Any]:
    """Returns the loss section that the run called name saved."""

    loss: dict[str, Any] = yaml.safe_load(pathlib.Path("runs", name, "config.yaml").read_text())["loss"]
    return loss


def refusal(capsys: pytest.CaptureFixture[str], *command: str) -> str:
    """Returns the last line of a command that is refused before it makes a run directory."""

    with pytest.raises(SystemExit) as exit_info:
        cli.main(list(command))
    assert exit_info.value.code == 2
    assert not pathlib.Path("runs").exists()
    return capsys.readouterr().err.splitlines()[-1]


@pytest.mark.usefixtures("in_process")
@pytest.mark.parametrize("variant", METHODS)
def test_its_argument_is_set_from_the_command_line_a_copied_config_or_a_sweep_and_saved(
    variant: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path, overrides = tiny(variant)
    chosen = ["loss.regularizer=hinge_std", "loss.regularizer_weight=0.5"]

    refused = refusal(capsys, "train", path, *overrides, *chosen, "loss.hinge_std_margn=0.5")
    assert "error: Unknown config key loss.hinge_std_margn. Keys under loss: hinge_std_margin, prediction, " in refused

    cli.main(["train", path, *overrides, "loss.hinge_std_margin=0.5", *chosen, "run.name=typed-0.5"])
    cli.main(["train", path, *overrides, *chosen, "loss.hinge_std_margin=3", "run.name=typed-3.0"])
    cli.main(["train", path, *overrides, *chosen, "run.name=default"])

    copied = load_config(path, overrides)
    copied["run"]["name"] = "copied"
    copied["loss"].update(regularizer="hinge_std", regularizer_weight=0.5, hinge_std_margin=3)
    pathlib.Path("mine.yaml").write_text(yaml.safe_dump(copied, sort_keys=False))
    cli.main(["train", "mine.yaml"])

    del copied["loss"]["hinge_std_margin"]
    copied["loss"]["regularizer"] = "none"
    copied["run"]["name"] = "swept"
    pathlib.Path("base.yaml").write_text(yaml.safe_dump(copied, sort_keys=False))
    settings = {"loss.hinge_std_margin": [0.5, 3], "loss.regularizer": ["hinge_std"]}
    pathlib.Path("grid.yaml").write_text(yaml.safe_dump({"config": "base.yaml", "settings": settings, "seeds": [0]}))
    cli.main(["sweep", "grid.yaml"])

    assert logged("typed-0.5") == logged("swept_hinge_std_margin=0.5_s0")
    assert logged("typed-3.0") == logged("swept_hinge_std_margin=3.0_s0") == logged("copied")
    assert len({logged(name)[0] for name in ("typed-0.5", "default", "typed-3.0")}) == 3
    margins = {name: saved(name)["hinge_std_margin"] for name in ("typed-0.5", "default", "typed-3.0", "copied")}
    assert margins == {"typed-0.5": 0.5, "default": 1.0, "typed-3.0": 3.0, "copied": 3.0}
    assert all(isinstance(margin, float) for margin in margins.values())


@pytest.mark.parametrize("variant", ["ijepa", "lewm"])
def test_a_misspelt_argument_in_a_copied_config_or_a_sweep_is_refused(
    variant: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path, overrides = tiny(variant)
    copied = load_config(path, [*overrides, "loss.regularizer=hinge_std"])
    pathlib.Path("base.yaml").write_text(yaml.safe_dump(copied, sort_keys=False))
    copied["loss"]["hinge_std_margn"] = 0.5
    pathlib.Path("mine.yaml").write_text(yaml.safe_dump(copied, sort_keys=False))
    grid = {"config": "base.yaml", "settings": {"loss.hinge_std_margn": [0.5]}, "seeds": [0]}
    pathlib.Path("grid.yaml").write_text(yaml.safe_dump(grid))

    error = "Unknown config key loss.hinge_std_margn. Keys under loss: hinge_std_margin, prediction, "
    assert error in refusal(capsys, "train", "mine.yaml")
    assert error in refusal(capsys, "sweep", "grid.yaml")


def test_a_new_method_registers_one_in_its_train_module_and_sweeps_its_argument(tmp_path: pathlib.Path) -> None:
    folder = new.copy_example("my_jepa")
    source = (
        "\n\nimport torch.nn.functional as F\n\n\n"
        f"{inspect.getsource(hinge_std)}\n\ncomponents.REGULARIZERS['hinge_std'] = hinge_std\n"
    )
    module = folder / "train.py"
    module.write_text(module.read_text().replace("\n\nclass Model", f"{source}\n\nclass Model"))
    small = {"runtime.device": "cpu", "optimization.max_steps": 1}
    small |= {f"model.{key}": value for key, value in TINY_IMAGE_MODEL.items()}
    settings = {**small, "loss.hinge_std_margin": [0.5, 3], "loss.regularizer": "hinge_std"}
    settings = {key: value if isinstance(value, list) else [value] for key, value in settings.items()}
    grid = {"config": "my_jepa/config.yaml", "settings": settings, "seeds": [0]}
    pathlib.Path("grid.yaml").write_text(yaml.safe_dump(grid))

    command = [str(pathlib.Path(sys.executable).parent / "jepa-playground"), "sweep", "grid.yaml"]
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=120)

    assert done.returncode == 0, done.stderr
    names = [f"my_jepa_fake_hinge_std_margin={margin}_s0" for margin in (0.5, 3.0)]
    assert [saved(name)["hinge_std_margin"] for name in names] == [0.5, 3.0]
    assert logged(names[0])[0] < logged(names[1])[0]


def shaped(
    embeddings: torch.Tensor,
    step: int,
    *rest: Any,
    bounds: tuple[float, float] = (0.5, 2.0),
    shape: Any = F.relu,
    **options: Any,
) -> torch.Tensor:
    """Penalises a standard deviation over the batch outside bounds."""

    assert not rest and not options
    low, high = bounds
    std = embeddings.float().std(dim=0)
    return (shape(low - std) + shape(std - high)).mean()


def test_only_an_argument_a_config_can_set_is_a_setting(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(components.REGULARIZERS, "shaped", shaped)
    path, overrides = tiny("ijepa")
    overrides += ["loss.regularizer=shaped"]

    for name in ("shaped_embeddings", "shaped_step", "shaped_rest", "shaped_options", "shaped_shape", "sigreg_step"):
        assert f"error: Unknown config key loss.{name}." in refusal(capsys, "train", path, *overrides, f"loss.{name}=1")
    assert "loss.shaped_bounds is [0.5, 2.0] in the config, so it takes 2 items, not 1: [3.0]." in refusal(
        capsys, "train", path, *overrides, "loss.shaped_bounds=[3.0]"
    )

    cli.main(["train", path, *overrides, "run.name=default"])
    cli.main(["train", path, *overrides, "loss.shaped_bounds=[3, 4]", "run.name=typed"])

    assert {key: value for key, value in saved("default").items() if "shaped" in key} == {"shaped_bounds": [0.5, 2.0]}
    assert saved("typed")["shaped_bounds"] == [3.0, 4.0]
    assert logged("default") != logged("typed")


def test_a_regulariser_whose_signature_python_cannot_read_leaves_the_other_settings_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="no signature found"):
        inspect.signature(torch.dist)
    monkeypatch.setitem(components.REGULARIZERS, "compiled", torch.dist)
    path, overrides = tiny("ijepa")

    cli.main(["train", path, *overrides, "loss.regularizer=hinge_std", "loss.hinge_std_margin=3", "run.name=own"])

    assert saved("own")["hinge_std_margin"] == 3.0


@pytest.mark.parametrize("variant", ["ijepa", "lewm"])
def test_an_argument_without_a_default_must_be_set(
    variant: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def scaled(embeddings: torch.Tensor, step: int, scale: float) -> torch.Tensor:
        return scale * hinge_std(embeddings, step)

    monkeypatch.setitem(components.REGULARIZERS, "scaled", scaled)
    path, overrides = tiny(variant)
    overrides += ["loss.regularizer=scaled", "loss.regularizer_weight=1"]

    error = (
        "error: loss.regularizer is 'scaled', which needs loss.scaled_scale. Set it on the command line or in the "
        "config file."
    )
    assert refusal(capsys, "train", path, *overrides).endswith(error)

    copied = load_config(path, overrides)
    copied["run"]["name"] = "copied"
    copied["loss"]["scaled_scale"] = 0.5
    pathlib.Path("mine.yaml").write_text(yaml.safe_dump(copied, sort_keys=False))
    cli.main(["train", "mine.yaml"])
    cli.main(["train", path, *overrides, "loss.scaled_scale=0.5", "run.name=typed"])
    cli.main(["train", path, *overrides, "loss.scaled_scale=2.0", "run.name=four-fold"])

    penalty = logged("typed", "regularizer_loss")[0]
    assert penalty > 0
    assert logged("four-fold", "regularizer_loss")[0] == pytest.approx(4 * penalty)
    assert logged("copied") == logged("typed")
    assert saved("copied")["scaled_scale"] == saved("typed")["scaled_scale"] == 0.5


def test_a_new_method_refuses_a_misspelt_argument_in_its_config_and_saves_the_default_of_one_left_out(
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = yaml.safe_load((new.EXAMPLE / "config.yaml").read_text())
    config["runtime"]["device"] = "cpu"
    config["model"].update(TINY_IMAGE_MODEL)
    config["optimization"]["max_steps"] = 1
    config["loss"]["regularizer"] = "hinge_std"
    pathlib.Path("left-out.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    config["loss"]["hinge_std_margn"] = 0.5
    pathlib.Path("misspelt.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    assert refusal(capsys, "train", "misspelt.yaml").endswith(
        "error: loss.regularizer is 'hinge_std', which does not take loss.hinge_std_margn. "
        "It takes: loss.hinge_std_margin."
    )
    cli.main(["train", "left-out.yaml"])
    assert saved("example_fake")["hinge_std_margin"] == 1.0


def test_a_config_may_keep_a_setting_of_a_regulariser_whose_name_starts_with_that_of_the_chosen_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(components.REGULARIZERS, "hinge", lambda embeddings, step: hinge_std(embeddings, step))
    path, overrides = tiny("ijepa")
    config = load_config(path, [*overrides, "loss.regularizer=hinge", "loss.hinge_std_margin=3"])
    pathlib.Path("mine.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    cli.main(["train", "mine.yaml", "run.name=hinge"])
    cli.main(["train", "mine.yaml", "loss.regularizer=hinge_std", "run.name=hinge_std"])

    assert logged("hinge")[0] < logged("hinge_std")[0]
