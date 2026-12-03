"""Tests for jepa_playground.run: the run directory, its metrics log and seeding."""

import json
import pathlib
import random
from typing import Any

import numpy as np
import pytest
import torch

from jepa_playground import run
from jepa_playground.config import load_config
from tests.test_train_smoke import IJEPA_CONFIG, VARIANTS

CPU = torch.device("cpu")
META = {"git_commit", "git_dirty", "argv", "python", "torch", "platform", "device", "device_name", "time"}


def config_in(directory: pathlib.Path, *overrides: str) -> dict[str, Any]:
    return load_config(str(VARIANTS / IJEPA_CONFIG), [f"run.dir={directory}", "run.name=first", *overrides])


def test_start_run_writes_a_config_that_loads_back_equal_and_the_run_metadata(tmp_path: pathlib.Path) -> None:
    config = config_in(tmp_path)

    path = run.start_run(config, CPU)

    assert path == tmp_path / "first"
    assert load_config(str(path / "config.yaml")) == config
    meta = json.loads((path / "meta.json").read_text())
    assert set(meta) == META
    assert meta["device"] == "cpu"


def test_a_second_run_with_the_same_name_is_refused_and_leaves_the_first_untouched(tmp_path: pathlib.Path) -> None:
    path = run.start_run(config_in(tmp_path), CPU)
    before = {child.name: child.read_bytes() for child in path.iterdir()}

    with pytest.raises(FileExistsError):
        run.start_run(config_in(tmp_path, "optimization.lr=0.5"), CPU)

    assert {child.name: child.read_bytes() for child in path.iterdir()} == before


def test_log_appends_one_json_line_per_call(tmp_path: pathlib.Path) -> None:
    records = [{"step": 0, "loss": 1.5}, {"step": 1, "loss": 1.25}]

    for record in records:
        run.log(tmp_path, record)

    lines = (tmp_path / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == records


def test_seed_everything_repeats_torch_numpy_and_random_draws() -> None:
    def draws() -> tuple[list[float], ...]:
        return torch.rand(3).tolist(), np.random.rand(3).tolist(), [random.random() for _ in range(3)]

    run.seed_everything(7)
    first = draws()
    run.seed_everything(7)
    again = draws()
    run.seed_everything(8)
    other = draws()

    assert again == first
    assert all(a != b for a, b in zip(first, other, strict=True))


def test_git_state_is_null_outside_a_repository(tmp_path: pathlib.Path) -> None:
    assert run.git_state(tmp_path) == (None, None)
