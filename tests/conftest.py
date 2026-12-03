"""Fixtures shared across test modules."""

import pathlib
import shutil

import pytest

from jepa_playground import run
from jepa_playground.variants.ijepa import train as ijepa_train
from tests.test_train_smoke import IJEPA_CONFIG, TINY_IMAGE_MODEL, as_overrides, shipped_config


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
