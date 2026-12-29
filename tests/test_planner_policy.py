"""Collecting with a world model that plans: how often it succeeds, what its data depends on and what it refuses."""

import pathlib
from typing import Any

import numpy as np
import pytest
import torch

from jepa_playground import collect, envs, planning, policies
from jepa_playground.data import episodes
from jepa_playground.planners import PLANNERS
from jepa_playground.policies import planner
from tests.conftest import run_cli
from tests.test_episodes import assert_same_windows
from tests.test_world_eval import ExactToyModel, LeaningToyModel, tiny_run

CPU = torch.device("cpu")
SMALL: dict[str, dict[str, Any]] = {
    "cem": {"samples": 32, "topk": 4, "iterations": 4},
    "icem": {"samples": 32, "topk": 4, "iterations": 4},
    "mppi": {"samples": 32, "topk": 4, "iterations": 4, "temperature": 0.05},
    "grad": {"samples": 8, "iterations": 10},
    "random": {},
}
TINY_SEARCH = ("horizon=2", "receding_horizon=2", "samples=4", "topk=2", "iterations=1", "device=cpu")


class TokenToyModel(LeaningToyModel):
    """Holds the position in each of 4 tokens a frame, and keeps how many plans it was given at once."""

    def __init__(self) -> None:
        super().__init__()
        self.plans_at_once: list[int] = []

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        return super().encode(frames)[:, :, None].expand(-1, -1, 4, -1)

    def rollout(self, latents: torch.Tensor, actions: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
        self.plans_at_once.append(len(actions) * actions.size(1))
        return super().rollout(latents[:, :, 0], actions, state)

    def cost(self, predicted: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        return super().cost(predicted, goal[:, 0])


def exact_planner(name: str = "cem", model: ExactToyModel | None = None, **changed: Any) -> policies.Policy:
    """A policy that plans with a model that knows the toy world exactly, or with the model given."""

    settings = {**planning.SETTINGS, "planner": name, "receding_horizon": 3, **changed}
    return planner.plan_with(model or ExactToyModel(), None, settings, SMALL[name], CPU)


def success_rate(policy: policies.Policy) -> float:
    # the way to a goal is at most 8 steps along each axis.
    return float(np.mean([success for _, success in collect.play_episodes("toy", policy, range(32), 10)]))


def collected(out: pathlib.Path, policy: policies.Policy, **settings: Any) -> episodes.LanceEpisodes:
    for _ in collect.collect(out, "toy", policies.add_noise(policy, 0.1), **{"max_steps": 6, **settings}):
        pass
    return episodes.load_episodes(out, num_steps=1)


def run_collect(monkeypatch: pytest.MonkeyPatch, out: pathlib.Path, run: pathlib.Path, *args: str) -> Any:
    run_cli(monkeypatch, collect.main, "env=toy", "policy=planner", f"run={run}", f"out={out}", *args)
    return episodes.load_episodes(out, num_steps=1)


@pytest.mark.parametrize("name", [name for name in PLANNERS if name != "random"])
def test_planning_with_an_exact_model_reaches_far_more_goals_than_random_actions(name: str) -> None:
    assert success_rate(exact_planner(name)) >= 0.95
    assert success_rate(policies.make("random", "toy")) <= 0.4


@pytest.mark.parametrize("name", list(PLANNERS))
def test_an_episode_is_the_same_whatever_is_played_beside_or_before_it(name: str, tmp_path: pathlib.Path) -> None:
    together = collected(tmp_path / "together.lance", exact_planner(name), episodes=5, num_envs=4)
    in_turn = collected(tmp_path / "in_turn.lance", exact_planner(name), episodes=5, num_envs=1)
    last = collected(tmp_path / "last.lance", exact_planner(name), episodes=1, seed=4)

    assert_same_windows(in_turn, together)
    offset = len(in_turn) - len(last)
    for index in range(len(last)):
        torch.testing.assert_close(last[index], in_turn[offset + index], rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("name", [name for name in PLANNERS if name != "random"])
def test_an_episode_is_the_same_however_many_plans_are_imagined_at_once(name: str, tmp_path: pathlib.Path) -> None:
    model = TokenToyModel()
    whole = collected(tmp_path / "whole.lance", exact_planner(name, model, batch_tokens=10_000), episodes=4)
    assert max(model.plans_at_once) == 4 * SMALL[name]["samples"]

    model.plans_at_once.clear()
    batched = collected(tmp_path / "batched.lance", exact_planner(name, model, batch_tokens=40), episodes=4)
    assert max(model.plans_at_once) <= 40 / 4
    assert_same_windows(batched, whole)


def test_the_command_plans_with_a_trained_run_and_repeats_itself_even_when_stopped(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tiny_run(tmp_path / "data")
    args = ("max_steps=5", "num_envs=2", *TINY_SEARCH)
    monkeypatch.setattr(collect, "EPISODES_PER_COMMIT", 2)
    whole = run_collect(monkeypatch, tmp_path / "whole.lance", run, "episodes=5", *args)
    assert "collecting episodes 1 to 5 of toy, policy planner" in capsys.readouterr().out

    stopped = tmp_path / "stopped.lance"
    run_collect(monkeypatch, stopped, run, "episodes=2", *args)
    capsys.readouterr()
    with pytest.raises(SystemExit):
        run_collect(monkeypatch, stopped, run, "episodes=5", *args, "samples=8")
    assert "was collected with samples=4, not 8: give the same settings" in capsys.readouterr().err
    # the same settings said another way: the default planner by name, the run by another path, other device and batch.
    same = ("planner=cem", "device=cpu", "batch_tokens=8", f"run={run.parent / '.' / run.name}")
    assert_same_windows(run_collect(monkeypatch, stopped, run, "episodes=5", *args, *same), whole)

    assert whole[0]["pixels"].shape == (1, 64, 64, 3)
    # the search starts from the spread of the data's actions, unclamped, and what is stored is still a legal action.
    limit = envs.make("toy", 1).single_action_space.high.max()  # type: ignore[attr-defined]
    assert all(window["action"].nan_to_num().abs().max() <= limit for window in whole)
    # only the last row of each episode has no action.
    assert sum(bool(window["action"].isnan().any()) for window in whole) == 5


def test_the_command_refuses_a_run_trained_on_another_environment(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run, out = tiny_run(tmp_path / "data"), tmp_path / "x.lance"
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, collect.main, "env=tworoom", "policy=planner", f"run={run}", f"out={out}", "episodes=1")
    assert exit_info.value.code == 2 and not out.exists()
    expected = f"main: error: the model of {run} was trained on toy, so it cannot plan in tworoom"
    assert capsys.readouterr().err.splitlines()[-1] == expected


def test_the_command_refuses_a_run_that_is_not_a_world_model(
    run_dir: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "x.lance"
    with pytest.raises(SystemExit) as exit_info:
        run_collect(monkeypatch, out, run_dir, "episodes=1", "device=cpu")
    assert exit_info.value.code == 2 and not out.exists()
    expected = "main: error: variant ijepa is not a world model, so policy planner cannot use it"
    assert capsys.readouterr().err.splitlines()[-1] == expected


@pytest.mark.parametrize("env_name", sorted(envs.ENVS))
def test_an_environment_shows_itself_at_its_goal_and_its_proprioception_and_stays_as_it_was(env_name: str) -> None:
    single = envs.make(env_name, 1).envs[0]
    env: Any = single.unwrapped
    observation, info = single.reset(seed=3)
    before = single.render()

    goal_frame = env.goal_frame()
    reported = (observation if isinstance(observation, dict) else info)["proprio"]
    np.testing.assert_array_equal(env.proprio(), reported)
    np.testing.assert_array_equal(single.render(), before)

    env._set_state(np.asarray(env.goal_state))
    # PushT takes a small step of its physics when its state is set.
    different = (np.abs(single.render().astype(int) - goal_frame.astype(int)) > 8).mean()  # type: ignore[union-attr]
    assert different < 0.001
    assert not np.array_equal(before, goal_frame)  # type: ignore[arg-type]
    assert single.step(np.zeros(single.action_space.shape, dtype=np.float32))[2]
