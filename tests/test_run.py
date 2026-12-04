"""Tests for jepa_playground.run: the run directory, its metrics log and seeding."""

import json
import pathlib
import random
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from jepa_playground import run
from jepa_playground.config import load_config
from tests.test_train_smoke import IJEPA_CONFIG, VARIANTS

CPU = torch.device("cpu")
META = {"git_commit", "git_dirty", "argv", "python", "torch", "platform", "device", "device_name", "runtime", "time"}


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


class Crash(Exception):
    pass


def toy_loop(config: dict[str, Any], crash_at: int | None = None) -> nn.Linear:
    """A user's own training loop on jepa_playground.run: 2 epochs of 3 steps on data drawn in the loop."""

    path = run.start_run(config, CPU)
    model = nn.Linear(config["width"], 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    state = run.load_checkpoint(path)
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    first_epoch, step = (0, 0) if state is None else (state["epoch"] + 1, state["step"])

    for epoch in range(first_epoch, 2):
        run.seed_epoch(config["run"]["seed"], epoch)
        for _ in range(3):
            if step == crash_at:
                raise Crash
            x = torch.randn(8, config["width"])
            loss = (model(x) - x.sum(dim=1, keepdim=True)).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            run.log(path, {"step": step, "epoch": epoch, "loss": loss.item()})
            step += 1
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "step": step}
        run.save_checkpoint(path, {**state, "config": config})
    return model


def test_a_hand_written_loop_crashed_in_epoch_1_and_resumed_ends_as_an_uninterrupted_one(
    tmp_path: pathlib.Path,
) -> None:
    def config(name: str, resume: bool = False, width: int = 4) -> dict[str, Any]:
        return {"run": {"name": name, "dir": str(tmp_path), "seed": 0, "resume": resume}, "width": width}

    straight = toy_loop(config("straight")).state_dict()
    with pytest.raises(Crash):
        toy_loop(config("crashed"), crash_at=5)
    resumed = toy_loop(config("crashed", resume=True)).state_dict()

    assert all(torch.equal(resumed[key], straight[key]) for key in straight)
    metrics = [(tmp_path / name / "metrics.jsonl").read_text() for name in ("straight", "crashed")]
    assert metrics[0] == metrics[1]
    assert [json.loads(line)["step"] for line in metrics[1].splitlines()] == list(range(6))
    with pytest.raises(ValueError, match="width"):
        toy_loop(config("crashed", resume=True, width=5))
