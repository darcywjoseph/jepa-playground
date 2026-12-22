"""Tests of jepa_playground.envs.bench, on the toy environment."""

import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
import pytest

from jepa_playground import envs, run
from jepa_playground.envs import bench
from tests.conftest import run_cli

COPIES = 4


class SlowEnv:
    """Stands in for a vector env on a fake clock: a step takes 10 ms, a render 30 ms and a reset 1 s.

    Copy 0 finishes at every third step after its reset. As in Gymnasium, stepping it again before a reset fails.
    """

    num_envs = COPIES

    def __init__(self, clock: list[float]) -> None:
        self.clock = clock
        self.renders = 0
        self.age = 0

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> None:
        self.clock[0] += 1.0
        self.age = 0

    def step(self, actions: np.ndarray) -> tuple[None, None, np.ndarray, np.ndarray, dict[str, Any]]:
        assert self.age < 3, "a finished copy was stepped"
        self.clock[0] += 0.01
        self.age += 1
        return None, None, np.array([self.age == 3, False, False, False]), np.zeros(COPIES, dtype=bool), {}

    def render(self) -> None:
        self.clock[0] += 0.03
        self.renders += 1


@pytest.fixture
def slow_env(monkeypatch: pytest.MonkeyPatch) -> SlowEnv:
    now = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])
    return SlowEnv(now)


@pytest.mark.parametrize(("render", "rate", "steps"), [(False, 400, 10), (True, 100, 3)])
def test_the_rate_counts_every_copy_and_leaves_out_warmup_and_resets(
    slow_env: Any, render: bool, rate: float, steps: int
) -> None:
    measured = bench.time_steps(slow_env, np.zeros((1, COPIES, 2)), render=render, seconds=0.095)

    assert measured == (pytest.approx(rate), steps)
    assert (slow_env.renders > 0) == render


def test_copies_that_reach_their_goal_do_not_stop_the_timing() -> None:
    env = envs.make("toy", 64, seed=0)
    actions = env.action_space.sample()
    assert any(env.step(actions)[2].any() for _ in range(3)), "no copy finishes, so this proves nothing"

    _, steps = bench.time_steps(env, actions[None], render=False, seconds=0.02)

    assert steps > 3


def test_the_result_has_both_rates_for_each_number_of_copies_and_round_trips_through_json(
    tmp_path: pathlib.Path,
) -> None:
    result = bench.run_env_bench("toy", [1, 3], seconds=0.01)

    assert (result["schema"], result["kind"]) == (run.SCHEMA, "bench-env")
    assert set(result["metrics"]) == {
        "steps_per_second_x1",
        "render_steps_per_second_x1",
        "steps_per_second_x3",
        "render_steps_per_second_x3",
    }
    assert all(value > 0 for value in result["metrics"].values())
    assert result["config"] == {"env": "toy", "run": {"name": "toy"}}
    assert result["data"] == {"copies": [1, 3], "seconds": 0.01}
    assert len(result["meta"]["steps"]) == len(result["meta"]["render_steps"]) == 2

    run.write_result(result, tmp_path / "result.json")
    assert json.loads((tmp_path / "result.json").read_text()) == result


def test_cli_prints_a_row_per_number_of_copies_and_writes_the_result(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "nested" / "toy.json"

    run_cli(monkeypatch, bench.main, "toy", "--copies", "1", "3", "--seconds", "0.01", "--out", str(out))

    metrics = json.loads(out.read_text())["metrics"]
    header, _, *rows, wrote = capsys.readouterr().out.splitlines()
    assert header.startswith("toy on ") and header.endswith(", 0.01 s per measurement")
    assert [row.split() for row in rows] == [
        [str(n), f"{metrics[f'steps_per_second_x{n}']:,.0f}", f"{metrics[f'render_steps_per_second_x{n}']:,.0f}"]
        for n in (1, 3)
    ]
    assert wrote == f"wrote {out}"


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["pong"], "unknown environment 'pong'"),
        (["toy", "--copies", "0"], "--copies must be at least 1"),
        (["toy", "--seconds", "0"], "--seconds must be more than 0"),
        (["toy", "--seconds", "nan"], "--seconds must be more than 0"),
    ],
)
def test_cli_errors_exit_2_with_one_line(
    argv: list[str], message: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, bench.main, *argv)

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1].startswith(f"main: error: {message}")


def test_cli_names_a_missing_extra_in_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delitem(sys.modules, "jepa_playground.envs.pusht", raising=False)
    monkeypatch.setitem(sys.modules, "pymunk", None)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, bench.main, "pusht")

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1].startswith("main: error: pusht needs the envs extra: pip install")
