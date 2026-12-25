"""Fixtures and helpers shared across test modules."""

import json
import pathlib
import shutil
import sys
from collections.abc import Callable
from typing import Any

import pytest
import torch
import yaml

import jepa_playground
from jepa_playground import run
from jepa_playground.config import load_config
from jepa_playground.variants.ijepa import train as ijepa_train

VARIANTS = pathlib.Path(jepa_playground.__file__).parent / "variants"
IJEPA_CONFIG = "ijepa/configs/cifar10_IJEPA.yaml"
# Image sizes and patch sizes stay as shipped: on a 4x4 patch grid the I-JEPA block masks leave too few
# context tokens in about 15% of batches.
TINY_IMAGE_MODEL = {
    "embedding_dimension": 16,
    "depth": 1,
    "num_heads": 2,
    "predictor_dimension": 16,
    "predictor_depth": 1,
    "predictor_num_heads": 2,
}


class Crash(Exception):
    """Raised by a test to stop a run part way."""


def run_cli(monkeypatch: pytest.MonkeyPatch, main: Callable[[], None], *argv: str) -> None:
    """Runs a command's main() as the command line `main <argv>` would."""

    monkeypatch.setattr(sys, "argv", ["main", *argv])
    main()


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    """Returns the records of a .jsonl file, one a line."""

    return [json.loads(line) for line in path.read_text().splitlines()]


def as_overrides(values: dict[str, Any], prefix: str = "") -> list[str]:
    """Flattens nested config values into the section.key=value strings a user would type.

    Args:
        values: nested dict of the values to replace, e.g. {"data": {"batch_size": 4}}.
        prefix: dotted path of values, ending in a dot, for the recursion.

    Returns:
        One override per leaf, e.g. ["data.batch_size=4"].
    """

    overrides = []
    for key, value in values.items():
        if isinstance(value, dict):
            overrides += as_overrides(value, f"{prefix}{key}.")
        else:
            text = json.dumps(value)
            assert yaml.safe_load(text) == value, f"{prefix}{key}={text} does not read back as {value!r}"
            overrides.append(f"{prefix}{key}={text}")
    return overrides


def randomise(module: torch.nn.Module) -> None:
    """Moves every weight of a new module off its start, where LeWM's predictor ignores the actions."""

    with torch.no_grad():
        for parameter in module.parameters():
            parameter.add_(0.2 * torch.randn_like(parameter))


def assert_each_action_matters(predict: Callable[[torch.Tensor], torch.Tensor], actions: torch.Tensor) -> None:
    """Fails unless giving any one frame the action of another, in actions [..., T, A], changes what predict returns."""

    predicted, shifted = predict(actions), actions.roll(1, dims=-2)
    for frame in range(actions.size(-2)):
        changed = actions.clone()
        changed[..., frame, :] = shifted[..., frame, :]
        assert (predict(changed) - predicted).abs().max() > 1e-3, f"the action of frame {frame} changes nothing"


def shipped_config(relative_path: str, overrides: list[str]) -> dict[str, Any]:
    return load_config(str(VARIANTS / relative_path), overrides)


@pytest.fixture(scope="session")
def trained_run(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """A tiny I-JEPA run on fake data, trained for one step."""

    tmp_path = tmp_path_factory.mktemp("ijepa")
    config = shipped_config(
        IJEPA_CONFIG,
        as_overrides(
            {
                "runtime": {"device": "cpu"},
                "data": {"data_dir": str(tmp_path / "no-data"), "batch_size": 128, "num_workers": 0, "fake_data": True},
                "model": TINY_IMAGE_MODEL,
                "optimization": {"max_steps": 1},
                "run": {"dir": str(tmp_path / "runs")},
            }
        ),
    )
    ijepa_train.train(config)
    return run.run_dir(config)


@pytest.fixture
def run_dir(trained_run: pathlib.Path, tmp_path: pathlib.Path) -> pathlib.Path:
    """A copy of the trained run that a test may change."""

    return shutil.copytree(trained_run, tmp_path / trained_run.name)
