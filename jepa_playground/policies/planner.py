"""A policy that plans with a trained world model to reach the goal of each episode."""

import pathlib
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

from jepa_playground import envs, planning, run, runtime, variants
from jepa_playground.policies.common import Policy
from jepa_playground.world_model import WorldModel

if TYPE_CHECKING:
    from gymnasium.vector import SyncVectorEnv

SETTINGS = {"run": "", "device": "auto", **planning.SETTINGS}


def chosen_settings(overrides: Sequence[str]) -> dict[str, Any]:
    """Returns what decides the actions of the policy `make` gives: its settings, the defaults among them.

    The device and batch_tokens are left out, as a collection may continue with others. The run is its full path.
    """

    settings, planner_settings = planning.read_settings(SETTINGS, overrides)
    del settings["device"], settings["batch_tokens"]
    return {**settings, **planner_settings, "run": str(pathlib.Path(settings["run"]).resolve())}


def make(env_name: str, overrides: Sequence[str] = ()) -> Policy:
    """Returns the policy that plans with the world model of a run.

    Args:
        env_name: the environment the policy will play, a key of jepa_playground.envs.ENVS.
        overrides: key=value settings. "run", the run directory, is required. The others are "device", those of
            jepa_playground.planning.SETTINGS and those of the planner, with the defaults they have in an evaluation.

    Raises:
        FileNotFoundError: if run is not the directory of a trained run.
        ValueError: if a setting is refused, the run's model is not a world model, has no predictor or was trained on
            another environment.
    """

    settings, planner_settings = planning.read_settings(SETTINGS, overrides)
    if not settings["run"]:
        raise ValueError("policy planner needs run=, the run directory of the world model to plan with")
    try:
        device = runtime.pick_device(settings["device"])
    except RuntimeError as error:
        raise ValueError(str(error)) from None

    config, checkpoint = run.load_trained(pathlib.Path(settings["run"]))
    method = variants.method(config)
    if method.load_world_model is None or method.held_out_episodes is None:
        raise ValueError(f"variant {config['variant']} is not a world model, so policy planner cannot use it")
    planning.check_predictor(config)
    # a run whose data names no environment is taken on trust.
    if (trained_on := method.env(config)) not in (None, env_name):
        raise ValueError(f"the model of {settings['run']} was trained on {trained_on}, so it cannot plan in {env_name}")
    statistics = None
    if settings["action_prior"] == "dataset":
        data = method.held_out_episodes(config, 1, 1)
        statistics = data.action_mean, data.action_std
    model = method.load_world_model(config, checkpoint, device)
    return plan_with(env_name, model, statistics, settings, planner_settings, device)


def plan_with(
    env_name: str,
    model: WorldModel,
    action_statistics: tuple[Tensor, Tensor] | None,
    settings: dict[str, Any],
    planner_settings: dict[str, Any],
    device: torch.device,
) -> Policy:
    """Returns the policy that plans with model in env_name, for the episodes that have not reached their goal.

    The other arguments are those of jepa_playground.planning.Replanner.
    """

    at_goal = envs.find(env_name).at_goal

    def play(env: "SyncVectorEnv", generators: Sequence[np.random.Generator]) -> Iterator[np.ndarray]:
        space: Any = env.single_action_space
        copies: list[Any] = [single.unwrapped for single in env.envs]

        def observe() -> tuple[np.ndarray, np.ndarray]:
            return np.stack(env.render()), np.stack([copy.proprio() for copy in copies]).astype(np.float32)

        replanner = planning.Replanner(
            model,
            np.stack([copy.goal_frame() for copy in copies]),
            space,
            action_statistics,
            settings,
            planner_settings,
            [int(generator.integers(2**63)) for generator in generators],
            device,
        )
        # plans for every copy at first: an episode that starts at its goal still takes a step.
        active = None
        while True:
            # a search that starts from the data's actions may leave the action space.
            yield np.clip(replanner.act(observe, active), space.low, space.high)
            active = np.array([not at_goal(copy) for copy in copies])

    return play
