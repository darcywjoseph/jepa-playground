"""World-model evaluation, on a model that knows the toy world exactly and through the command on a tiny run."""

import math
import pathlib
import sys
from typing import Any

import numpy as np
import pytest
import torch
from torchvision.io import read_image

from jepa_playground import envs, planning, results, run
from jepa_playground.data.episodes import Episodes, EpisodeSubset
from jepa_playground.envs import toy_world
from jepa_playground.eval import __main__ as eval_cli
from jepa_playground.eval import world
from jepa_playground.planners import common
from jepa_playground.variants.vjepa2 import train_ac
from tests.conftest import read_jsonl
from tests.test_bench import tiny_config

CPU = torch.device("cpu")
PLAN = {"env": "toy", "planner": "cem", "episodes": 8, "horizon": 5, "receding_horizon": 5}
PLAN = {**PLAN, "goal_offset_steps": 25, "eval_budget": 50, "seed": 42, "action_prior": "dataset", "batch_tokens": 2048}


class ExactToyModel:
    """A world model whose latent is the disc's position and whose rollout is the toy world's own step."""

    action_block = 1

    def __init__(self, moves: bool = True) -> None:
        self.moves = moves  # False imagines that no action moves the disc

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        red = ((frames[..., 0, :, :] > 200) & (frames[..., 1, :, :] < 60)).float()  # [B, T, H, W]
        pixel = (torch.arange(toy_world.SIZE) + 0.5) / toy_world.SIZE
        area = red.sum(dim=(-1, -2))
        return torch.stack([(red.sum(dim=-2) * pixel).sum(-1) / area, (red.sum(dim=-1) * pixel).sum(-1) / area], -1)

    def rollout(self, latents: torch.Tensor, actions: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
        position, steps = latents[:, None, -1], []
        for action in actions.unbind(2):
            position = toy_world.step(position, action) if self.moves else position.expand(-1, actions.size(1), -1)
            steps.append(position)
        return torch.stack(steps, dim=2)

    def cost(self, predicted: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        return (predicted[:, :, -1] - goal[:, None]).norm(dim=-1)


class ExactAngleModel(ExactToyModel):
    """A world model of `angle_episodes`, whose latent is the disc's position, then the sine and cosine of its angle."""

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        return self.with_angle(super().encode(frames))

    def rollout(self, latents: torch.Tensor, actions: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
        return self.with_angle(super().rollout(latents[..., :2], actions, state))

    @staticmethod
    def with_angle(position: torch.Tensor) -> torch.Tensor:
        return torch.cat([position, torch.nn.functional.normalize(position - 0.5, dim=-1)], dim=-1)


def angle_episodes(count: int, length: int, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, torch.Tensor]]:
    """Returns toy episodes whose state is the direction of the disc from the centre, an angle in [0, 2 pi)."""

    monkeypatch.setitem(envs.ENVS, "toy", envs.ENVS["toy"]._replace(state_names=("angle",), angles=("angle",)))
    made = toy_world.episodes(count, length, seed=1)
    for episode in made:
        x, y = (episode["state"] - 0.5).T
        episode["state"] = torch.atan2(x, y)[:, None] % (2 * math.pi)
    return made


def episodes(num_steps: int, frameskip: int = 1) -> Episodes:
    return Episodes.from_episodes(toy_world.episodes(20, 32, seed=1), num_steps, frameskip)


def test_planning_with_an_exact_model_reaches_goals_that_a_model_blind_to_actions_does_not() -> None:
    plan, settings = {**PLAN, "episodes": 16, "eval_budget": 20}, {"samples": 64, "topk": 8, "iterations": 5}
    exact, _ = world.plan_episodes(ExactToyModel(), episodes(26), plan, settings, CPU)
    blind, _ = world.plan_episodes(ExactToyModel(moves=False), episodes(26), plan, settings, CPU)
    assert exact["success_rate"] == exact["success_rate_unsolved"] == 1.0
    # a disc moved at random still passes within reach of some goals.
    assert blind["success_rate"] < 1.0


@pytest.mark.parametrize(
    ("at_goal", "expected"),
    [
        (3, {"success_rate": 0.375, "solved_at_start": 0.375, "success_rate_unsolved": 0.0}),
        (8, {"success_rate": 1.0, "solved_at_start": 1.0}),
    ],
)
def test_planning_that_never_moves_succeeds_only_where_the_start_is_at_the_goal(
    at_goal: int, expected: dict[str, float], monkeypatch: pytest.MonkeyPatch
) -> None:
    def still(cost_fn, horizon, low, high, init, generators, *, num_envs=1):  # type: ignore[no-untyped-def]
        return torch.zeros_like(common.initial_plan(horizon, low, high, init, num_envs))

    monkeypatch.setitem(planning.PLANNERS, "cem", still)
    made = toy_world.episodes(8, 26, seed=1)  # each ends more than SUCCESS_RADIUS from its start
    for episode in made[:at_goal]:
        episode["state"][-1] = episode["state"][0]

    plan = {**PLAN, "eval_budget": 3}
    metrics, planned = world.plan_episodes(ExactToyModel(), Episodes.from_episodes(made, 26), plan, {}, CPU)
    assert metrics == expected
    assert sorted(planned, key=lambda episode: episode["episode"]) == [
        {"episode": index, "step": 0, "solved_at_start": index < at_goal, "success": index < at_goal}
        for index in range(8)
    ]


def test_the_rates_of_planning_are_those_of_the_episodes_it_lists() -> None:
    made = toy_world.episodes(8, 26, seed=1)
    for episode in made[:2]:
        episode["state"][-1] = episode["state"][0]
    # too few steps to reach every goal, even with an exact model.
    plan, settings = {**PLAN, "eval_budget": 4}, {"samples": 64, "topk": 8, "iterations": 5}
    metrics, planned = world.plan_episodes(ExactToyModel(), Episodes.from_episodes(made, 26), plan, settings, CPU)

    others = [episode["success"] for episode in planned if not episode["solved_at_start"]]
    assert len(others) == 6
    assert 0 < sum(others) < 6
    assert metrics == {
        "success_rate": sum(episode["success"] for episode in planned) / 8,
        "solved_at_start": 2 / 8,
        "success_rate_unsolved": sum(others) / 6,
    }


@pytest.mark.parametrize(
    ("successes", "n", "low", "high"),
    [(48, 50, 86.5, 98.9), (184, 200, 87.4, 95.0), (35, 50, 56.2, 80.9), (50, 50, 92.9, 100.0), (0, 50, 0.0, 7.1)],
)
def test_the_wilson_interval_is_that_of_scipy(successes: int, n: int, low: float, high: float) -> None:
    interval = world.wilson(successes, n)

    assert [round(100 * bound, 1) for bound in interval] == [low, high]
    assert 0 <= interval[0] < interval[1] <= 1


def test_the_wilson_interval_ends_exactly_at_0_and_1() -> None:
    # 14 is an n where rounding moves both ends.
    assert world.wilson(0, 14)[0] == 0.0
    assert world.wilson(14, 14)[1] == 1.0


def test_two_planners_start_from_the_same_rows_of_the_dataset(tmp_path: pathlib.Path) -> None:
    made = [toy_world.episodes(1, 26 + 4 * index, seed=index)[0] for index in range(6)]
    held_out = EpisodeSubset(Episodes.from_episodes(made, 26), torch.tensor([1, 3, 4]))
    plan = {**PLAN, "horizon": 1, "receding_horizon": 1, "eval_budget": 1}
    _, searched = world.plan_episodes(
        ExactToyModel(), held_out, plan, {"samples": 4, "topk": 2, "iterations": 1}, CPU, tmp_path
    )
    _, drawn = world.plan_episodes(ExactToyModel(), held_out, {**plan, "planner": "random"}, {"std": None}, CPU)

    starts = [(episode["episode"], episode["step"]) for episode in searched]
    assert starts == [(episode["episode"], episode["step"]) for episode in drawn]
    assert {episode for episode, _ in starts} <= {1, 3, 4}
    # the first image logged is the frame each episode starts from, side by side.
    first = next(line for line in read_jsonl(tmp_path / "media.jsonl") if line["kind"] == "plan")
    frames = torch.cat([made[episode]["pixels"][step] for episode, step in starts], dim=1)
    assert torch.equal(read_image(str(tmp_path / first["path"])), frames.movedim(-1, 0))


def test_planning_logs_each_step_of_every_episode_for_the_viewer_without_changing_the_result(
    tmp_path: pathlib.Path,
) -> None:
    plan = {**PLAN, "episodes": 12, "horizon": 3, "receding_horizon": 3, "eval_budget": 13}
    settings = {"samples": 32, "topk": 4, "iterations": 5}
    logged, planned = world.plan_episodes(ExactToyModel(), episodes(26), plan, settings, CPU, tmp_path)
    lines = read_jsonl(tmp_path / "media.jsonl")
    goal, steps = lines[0], lines[1:]

    assert (logged, planned) == world.plan_episodes(ExactToyModel(), episodes(26), plan, settings, CPU)
    assert (goal["kind"], goal["meta"]["episodes"], goal["meta"]["columns"]) == ("plan_goal", 12, world.SHEET_COLUMNS)
    assert sum(goal["meta"]["solved"]) / 12 == logged["solved_at_start"]
    assert [(line["kind"], line["step"]) for line in steps] == [("plan", step) for step in range(14)]
    assert read_image(str(tmp_path / steps[0]["path"])).shape == (3, 2 * toy_world.SIZE, 10 * toy_world.SIZE)
    # plans that cost the same are ordered in another way on another CPU, which can change how many searches it takes.
    searches = [step for step in range(0, 13, 3) if not all(steps[step]["meta"]["success"])]
    assert [step for step, line in enumerate(steps) if "cost" in line["meta"]] == searches
    assert torch.tensor(steps[0]["meta"]["cost"]).shape == (12, 5)
    # no plan is made for an episode that has succeeded, nor any once all have.
    done = steps[3]["meta"]["success"]
    assert 0 < sum(done) < 12 and all(steps[12]["meta"]["success"])
    assert [len(costs) for costs in steps[3]["meta"]["cost"]] == [0 if reached else 5 for reached in done]
    assert sum(steps[-1]["meta"]["success"]) == round(logged["success_rate"] * 12)
    assert all(len(line["meta"]["distance"]) == 12 for line in steps)


class LeaningToyModel(ExactToyModel):
    """Imagines the disc off its place by the proprioception, so a plan depends on it."""

    def rollout(self, latents: torch.Tensor, actions: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
        assert state is not None
        return super().rollout(latents + state - 0.5, actions)


class TokenToyModel(LeaningToyModel):
    """Holds the position in each of 4 tokens a frame, and keeps how many plans it was given at once."""

    def __init__(self) -> None:
        super().__init__()
        self.plans_at_once: list[int] = []

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        return super().encode(frames)[..., None, :].expand(-1, -1, 4, -1)

    def rollout(self, latents: torch.Tensor, actions: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
        self.plans_at_once.append(len(actions) * actions.size(1))
        return super().rollout(latents[:, :, 0], actions, state)[..., None, :].expand(-1, -1, -1, 4, -1)

    def cost(self, predicted: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        return super().cost(predicted[..., 0, :], goal[:, 0])


@pytest.mark.parametrize("name", list(planning.PLANNERS))
def test_an_episode_is_planned_the_same_whatever_episodes_are_planned_with_it(
    name: str, tmp_path: pathlib.Path
) -> None:
    search = [] if name == "random" else ["samples=8", "iterations=2", *(["topk=4"] if name != "grad" else [])]
    model = TokenToyModel()

    def planned(count: int, batch_tokens: int) -> list[Any]:
        """Returns the result and what is logged of each of the first 6 episodes, planned with count at once."""

        settings, own = planning.read_settings(PLAN, [f"planner={name}", *search])
        settings = {**settings, "episodes": count, "horizon": 3, "receding_horizon": 2, "eval_budget": 12}
        settings["batch_tokens"] = batch_tokens
        out = tmp_path / f"{count}-{batch_tokens}"
        _, result = world.plan_episodes(model, episodes(26), settings, own, CPU, out)
        logged = [line["meta"] for line in read_jsonl(out / "media.jsonl") if line["kind"] == "plan"]
        return [result[:6], *([meta.get(key, [])[:6] for key in ("success", "distance", "cost")] for meta in logged)]

    together = planned(6, batch_tokens=6 * 8 * 4)
    assert name == "random" or max(model.plans_at_once) == 6 * 8
    model.plans_at_once.clear()
    assert planned(6, batch_tokens=1) == planned(12, batch_tokens=5 * 8 * 4) == together
    assert name == "random" or max(model.plans_at_once) == 5 * 8


def test_a_copy_planned_beside_finished_ones_acts_as_it_does_alone() -> None:
    def seen(seed: int) -> tuple[np.ndarray, np.ndarray]:
        generator = torch.Generator().manual_seed(seed)
        states = toy_world.MARGIN + torch.rand(3, 2, generator=generator) * (1 - 2 * toy_world.MARGIN)
        frames = (toy_world.draw(states, torch.full((3, 1, 1), 0.45)) * 255).byte().movedim(-3, -1)
        return frames.numpy(), torch.rand(3, 2, generator=generator).numpy()

    def replanner(rows: list[int]) -> planning.Replanner:
        settings = {**PLAN, "horizon": 4, "receding_horizon": 2}
        search = {"samples": 16, "topk": 4, "iterations": 2}
        space = envs.make("toy", 1).single_action_space
        return planning.Replanner(LeaningToyModel(), seen(0)[0][rows], space, None, settings, search, rows, CPU)

    whole, alone = replanner([0, 1, 2]), replanner([2])
    for step in range(6):
        frames, proprio = seen(step + 1)
        # the middle copy has finished by the second plan.
        together = whole.act(lambda: (frames, proprio), None if step < 2 else np.array([True, False, True]))  # noqa: B023
        single = alone.act(lambda: (frames[2:], proprio[2:]))  # noqa: B023
        assert np.array_equal(together[2], single[0])


def test_planning_needs_only_the_first_and_last_step_of_a_window() -> None:
    plan, settings = {**PLAN, "eval_budget": 10}, {"samples": 16, "topk": 4, "iterations": 2, "std": None}
    ends = world.plan_episodes(ExactToyModel(), episodes(2, frameskip=25), plan, settings, CPU)
    assert ends == world.plan_episodes(ExactToyModel(), episodes(26), plan, settings, CPU)


def test_planning_repeats_itself_and_leaves_the_global_random_state_alone() -> None:
    settings = {"samples": 16, "topk": 4, "iterations": 2}
    plan = {**PLAN, "episodes": 4, "eval_budget": 10}
    state = torch.get_rng_state()
    first = world.plan_episodes(ExactToyModel(), episodes(26), plan, settings, CPU)
    assert torch.equal(torch.get_rng_state(), state)
    torch.manual_seed(1)
    assert world.plan_episodes(ExactToyModel(), episodes(26), plan, settings, CPU) == first


def test_a_random_policy_reaches_fewer_goals_than_planning_with_an_exact_model() -> None:
    plan, settings = {**PLAN, "episodes": 16}, {"samples": 64, "topk": 8, "iterations": 5}
    exact, _ = world.plan_episodes(ExactToyModel(), episodes(26), plan, settings, CPU)
    chance, _ = world.plan_episodes(ExactToyModel(), episodes(26), {**plan, "planner": "random"}, {"std": None}, CPU)
    assert exact["success_rate"] == 1.0 and chance["success_rate"] < 1.0


def test_each_random_draw_is_centred_on_the_mean_of_the_data_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    starts = []
    draw = planning.PLANNERS["random"]

    def recorded(cost_fn, horizon, low, high, init, generators, **settings):  # type: ignore[no-untyped-def]
        starts.append(init)
        return draw(cost_fn, horizon, low, high, init, generators, **settings)

    monkeypatch.setitem(planning.PLANNERS, "random", recorded)
    data = episodes(26)
    plan = {**PLAN, "planner": "random", "episodes": 2, "horizon": 3, "receding_horizon": 1, "eval_budget": 3}
    world.plan_episodes(ExactToyModel(), data, plan, {"std": None}, CPU)

    assert len(starts) == 3
    assert all(torch.equal(start, data.action_mean.expand(2, 3, -1)) for start in starts)


def test_planning_refuses_data_with_too_few_starting_points() -> None:
    with pytest.raises(ValueError, match="too few"):
        world.plan_episodes(ExactToyModel(), episodes(32), {**PLAN, "episodes": 50}, {}, CPU)


def test_planning_starts_from_every_starting_point_when_there_are_as_many_as_episodes() -> None:
    eight = Episodes.from_episodes(toy_world.episodes(8, 26, seed=1), 26)
    settings = {"samples": 64, "topk": 8, "iterations": 5}
    assert world.plan_episodes(ExactToyModel(), eight, PLAN, settings, CPU)[0]["success_rate"] == 1.0


def test_each_replan_starts_its_new_steps_at_the_mean_of_the_data_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    starts = []

    def first_guess(cost_fn, horizon, low, high, init, generators, *, num_envs=1):  # type: ignore[no-untyped-def]
        starts.append(common.initial_plan(horizon, low, high, init, num_envs))
        return starts[-1]

    monkeypatch.setitem(planning.PLANNERS, "cem", first_guess)
    data = episodes(26)
    plan = {**PLAN, "episodes": 2, "horizon": 3, "receding_horizon": 1, "eval_budget": 3}
    world.plan_episodes(ExactToyModel(), data, plan, {}, CPU)

    assert len(starts) == 3 and data.action_mean.abs().min() > 0
    assert all(torch.equal(start, data.action_mean.expand(2, 3, -1)) for start in starts)


def test_rollout_error_is_near_zero_for_an_exact_model_and_grows_with_horizon_when_copying() -> None:
    metrics = world.rollout_error(ExactToyModel(), episodes(4), {"windows": 50, "seed": 0}, CPU)
    copies = [metrics[f"copy_mse_h{h}"] for h in (1, 2, 3)]
    # the latent is a centroid of whole pixels, so it is not the position to the last digit.
    assert all(metrics[f"mse_h{h}"] < 1e-4 for h in (1, 2, 3))
    assert copies == sorted(copies) and copies[0] > 10 * metrics["mse_h1"]


def test_the_state_probe_reads_the_position_from_a_latent_that_holds_it() -> None:
    settings = {"env": "toy", "windows": 200, "test_fraction": 0.2, "ridge": 1.0, "seed": 0}
    assert world.state_probe(ExactToyModel(), episodes(2), settings, CPU)["r2"] > 0.99


def test_the_state_probe_reads_an_angle_the_latent_holds_in_full(monkeypatch: pytest.MonkeyPatch) -> None:
    made = Episodes.from_episodes(angle_episodes(20, 32, monkeypatch), 1)
    settings = {"env": "toy", "windows": 500, "test_fraction": 0.2, "ridge": 1.0, "seed": 0}
    assert world.state_probe(ExactAngleModel(), made, settings, CPU)["r2"] > 0.99


def test_the_state_probe_leaves_a_state_dimension_that_never_varies_out_of_its_score() -> None:
    made = toy_world.episodes(20, 2, seed=1)
    for episode in made:
        episode["state"] = torch.cat([episode["state"], torch.full((2, 1), 0.1)], dim=1)
    settings = {"env": "toy", "windows": 200, "test_fraction": 0.2, "ridge": 1.0, "seed": 0}
    assert world.state_probe(ExactToyModel(), Episodes.from_episodes(made, 1), settings, CPU)["r2"] > 0.99


def test_the_world_tasks_refuse_held_out_episodes_too_short_for_a_window() -> None:
    short = Episodes.from_episodes(toy_world.episodes(4, 3, seed=1), 4)
    with pytest.raises(ValueError, match="no window"):
        world.rollout_error(ExactToyModel(), short, {"windows": 10, "seed": 0}, CPU)


def test_the_state_probe_reads_the_state_column_of_its_environment() -> None:
    # TwoRoom data has the agent's position as "proprio" and no "state" column.
    two_room = [
        {key: episode[key] for key in ("pixels", "action", "proprio")} for episode in toy_world.episodes(20, 2, 1)
    ]
    settings = {"env": "tworoom", "windows": 200, "test_fraction": 0.2, "ridge": 1.0, "seed": 0}
    assert world.state_probe(ExactToyModel(), Episodes.from_episodes(two_room, 1), settings, CPU)["r2"] > 0.99


def tiny_run(tmp_path: pathlib.Path, seed: int = 0) -> pathlib.Path:
    config = tiny_config("vjepa2_ac", tmp_path)
    config["run"]["seed"] = seed
    torch.manual_seed(seed)
    path = run.start_run(config, CPU)
    model = train_ac.build(config, CPU)[0]
    state = {"predictor": model.predictor.state_dict(), "encoder": model.encoder.state_dict()}
    run.save_checkpoint(path, {**state, "epoch": 0, "step": 1, "config": config})
    return path


def test_a_planning_log_of_few_episodes_says_how_many_are_across_its_images(tmp_path: pathlib.Path) -> None:
    plan = {**PLAN, "episodes": 4, "horizon": 1, "receding_horizon": 1, "eval_budget": 1}
    world.plan_episodes(ExactToyModel(), episodes(26), plan, {"samples": 4, "topk": 2, "iterations": 1}, CPU, tmp_path)
    goal = read_jsonl(tmp_path / "media.jsonl")[0]

    assert read_image(str(tmp_path / goal["path"])).shape[2] == goal["meta"]["columns"] * toy_world.SIZE


def test_the_eval_command_names_a_missing_extra_in_one_line(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def without_the_extra(*args: object) -> None:
        raise ImportError("toy needs the envs extra")

    monkeypatch.setattr(eval_cli, "world_task", without_the_extra)
    monkeypatch.setattr(sys, "argv", ["eval", str(tmp_path), "plan", "--device", "cpu"])

    with pytest.raises(SystemExit) as exit_info:
        eval_cli.main()

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == "eval: error: toy needs the envs extra"


def test_the_eval_command_writes_results_the_table_can_read(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tiny_run(tmp_path)
    # the run's method names its environment, so no task is told env=.
    plan = "plan episodes=2 horizon=1 receding_horizon=1 goal_offset_steps=2 eval_budget=2"
    tasks = (f"{plan} samples=4 topk=2 iterations=1", f"{plan} planner=random", "rollout horizon=2 windows=4")
    for task in (*tasks, "state_probe"):
        # settings may come before or after --device.
        first, *rest = task.split()
        monkeypatch.setattr(sys, "argv", ["eval", str(path), first, *rest[:1], "--device", "cpu", *rest[1:]])
        eval_cli.main()

    printed = capsys.readouterr().out
    for result in results.load_results([path]):
        assert all(f"{key} {value:.4g}" in printed for key, value in result["metrics"].items())
        assert ("solved_at_start" in result["metrics"]) == result["kind"].startswith("plan")
        assert ("episodes" in result) == result["kind"].startswith("plan")
    rows = results.aggregate(results.load_results([path]))
    assert {row["kind"] for row in rows} == {"plan", "plan-random", "rollout", "state_probe"}
    for row in (row for row in rows if row["metric"] == "success_rate"):
        interval = f"success_rate {row['mean']:.4g} (95% interval {row['low']:.4g} to {row['high']:.4g}),"
        assert any(interval in line and f"result-{row['kind']}.json" in line for line in printed.splitlines())
    assert (path / "result-plan-random.json").is_file()
    plan_data = next(r["data"] for r in results.load_results([path]) if r["kind"] == "plan")
    assert plan_data["samples"] == 4 and plan_data["goal_offset_steps"] == 2 and plan_data["env"] == "toy"
    assert "batch_tokens" not in plan_data


def test_the_plan_command_reads_only_the_start_and_goal_frame_of_each_episode(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    windows_read, read = [], Episodes.__getitem__

    def recorded(self: Episodes, index: int) -> dict[str, torch.Tensor]:
        window = read(self, index)
        windows_read.append((len(window["pixels"]), self.frameskip))
        return window

    monkeypatch.setattr(Episodes, "__getitem__", recorded)
    task = "plan planner=random episodes=3 horizon=1 receding_horizon=1 goal_offset_steps=10 eval_budget=1"
    monkeypatch.setattr(sys, "argv", ["eval", str(tiny_run(tmp_path / "data")), *task.split(), "--device", "cpu"])
    eval_cli.main()
    assert windows_read == [(2, 10)] * 3


def test_planning_results_of_two_seeds_are_averaged_though_other_episodes_succeed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = [tiny_run(tmp_path / f"seed{seed}" / "data", seed) for seed in (0, 1)]
    task = "plan episodes=20 horizon=1 receding_horizon=1 goal_offset_steps=10 eval_budget=10 samples=4 topk=2"
    for path in paths:
        monkeypatch.setattr(sys, "argv", ["eval", str(path), *task.split(), "iterations=1", "--device", "cpu"])
        eval_cli.main()

    first, second = results.load_results(paths)
    assert first["episodes"] != second["episodes"]
    assert {row["n"] for row in results.aggregate([first, second])} == {2}


@pytest.mark.parametrize(
    ("task", "message"),
    [
        ("plan env=moon", "env is 'moon'; give env= one of: cube, pusht, reacher, scene, toy, tworoom."),
        ("state_probe env=moon", "env is 'moon'; give env= one of: cube, pusht, reacher, scene, toy, tworoom."),
        ("plan env=toy planner=sgd", "planner is 'sgd'; choose from cem, icem, mppi, grad, random."),
        ("plan env=toy horizon=2", "receding_horizon is 5; use 1 to horizon, 2."),
        (
            "rollout samples=4",
            "Unknown config key samples. Keys at the top level: horizon, seed, windows.",
        ),
        ("agreement", "agreement compares two runs; give other=<run_dir>."),
        ("agreement other=", "agreement compares two runs; give other=<run_dir>."),
        (
            "agreement other=runs/b checkpoint=all",
            "agreement compares the final checkpoints of two runs, so it takes no checkpoint= or phase=.",
        ),
    ],
)
def test_the_eval_command_refuses_a_bad_setting_in_one_line(
    task: str, message: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["eval", str(tmp_path), *task.split(), "--device", "cpu"])
    with pytest.raises(SystemExit):
        eval_cli.main()
    assert capsys.readouterr().err.splitlines()[-1] == f"eval: error: {message}"
