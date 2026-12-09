"""Fixtures and helpers shared across test modules."""

import json
import pathlib
import shutil
import sys
from collections.abc import Callable
from typing import Any

import pytest

from jepa_playground import run
from jepa_playground.variants.ijepa import train as ijepa_train


class Crash(Exception):
    """Raised by a test to stop a run part way."""


def run_cli(monkeypatch: pytest.MonkeyPatch, main: Callable[[], None], *argv: str) -> None:
    """Runs a command's main() as the command line `main <argv>` would."""

    monkeypatch.setattr(sys, "argv", ["main", *argv])
    main()


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    """Returns the records of a .jsonl file, one a line."""

    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture(scope="session")
def trained_run(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """A tiny I-JEPA run on fake data, trained for one step."""

    # imported here, as test_train_smoke imports the helpers above from this module.
    from tests.test_train_smoke import IJEPA_CONFIG, TINY_IMAGE_MODEL, as_overrides, shipped_config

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
