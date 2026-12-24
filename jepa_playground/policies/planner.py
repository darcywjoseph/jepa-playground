"""A policy that plans with a trained world model to reach the goal of each episode."""

import pathlib
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch
from torch import Tensor

from jepa_playground import planning, run, runtime, variants
from jepa_playground.policies.common import Policy
from jepa_playground.world_model import WorldModel

if TYPE_CHECKING:
    from gymnasium.vector import SyncVectorEnv

SETTINGS = {"run": "", "device": "auto", **planning.SETTINGS}


class View(NamedTuple):
    """How to read from an environment what a world model needs and its frames do not show."""

    goal_frame: Callable[[Any], np.ndarray]  # the environment at the goal its reset chose, uint8 [H, W, 3]
    proprio: Callable[[Any], np.ndarray]  # [P], as the datasets hold it


VIEWS = {
    "cube": View(lambda env: env.goal_frame(), lambda env: env.proprio()),
    "pusht": View(lambda env: env._goal, lambda env: env._get_obs()[[0, 1, -2, -1]]),
    "reacher": View(lambda env: env.goal_frame(), lambda env: env.proprio()),
    "scene": View(lambda env: env.goal_frame(), lambda env: env.proprio()),
    "toy": View(lambda env: env.goal_frame(), lambda env: env.state.numpy()),
    "tworoom": View(lambda env: env._target_img.numpy().transpose(1, 2, 0), lambda env: env.agent_position.numpy()),
}


def chosen_settings(overrides: Sequence[str]) -> dict[str, Any]:
    """Returns what decides the actions of the policy `make` gives: its settings, the defaults among them.

    The device is left out, as a collection may continue on another, and the run is given as its full path.
    """

    settings, planner_settings = planning.read_settings(SETTINGS, overrides)
    del settings["device"]
    return {**settings, **planner_settings, "run": str(pathlib.Path(settings["run"]).resolve())}


def make(env_name: str, overrides: Sequence[str] = ()) -> Policy:
    """Returns the policy that plans with the world model of a run.

    Args:
        env_name: a key of VIEWS.
        overrides: key=value settings. "run", the run directory, is required. The others are "device", those of
            jepa_playground.planning.SETTINGS and those of the planner, with the defaults they have in an evaluation.

    Raises:
        FileNotFoundError: if run is not the directory of a trained run.
        ValueError: if a setting is refused, the run's model is not a world model or was trained on another
            environment, or env_name has no goal frame.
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
    # a run whose data names no environment is taken on trust.
    if (trained_on := method.env(config)) not in (None, env_name):
        raise ValueError(f"the model of {settings['run']} was trained on {trained_on}, so it cannot plan in {env_name}")
    statistics = None
    if settings["action_prior"] == "dataset":
        data = method.held_out_episodes(config, 1, 1)
        statistics = data.action_mean, data.action_std
    model = method.load_world_model(config, checkpoint, device)
    return plan_with(model, env_name, statistics, settings, planner_settings, device)


def plan_with(
    model: WorldModel,
    env_name: str,
    action_statistics: tuple[Tensor, Tensor] | None,
    settings: dict[str, Any],
    planner_settings: dict[str, Any],
    device: torch.device,
) -> Policy:
    """Returns the policy that plans with model; the arguments are those of jepa_playground.planning.Replanner."""

    if env_name not in VIEWS:
        raise ValueError(f"{env_name} has no goal frame to plan to; the environments that have one are {sorted(VIEWS)}")
    view = VIEWS[env_name]

    def play(env: "SyncVectorEnv", generators: Sequence[np.random.Generator]) -> Iterator[np.ndarray]:
        space: Any = env.single_action_space
        copies = [single.unwrapped for single in env.envs]

        def observe() -> tuple[np.ndarray, np.ndarray]:
            return np.stack(env.render()), np.stack([view.proprio(copy) for copy in copies]).astype(np.float32)

        replanner = planning.Replanner(
            model,
            np.stack([view.goal_frame(copy) for copy in copies]),
            space,
            action_statistics,
            settings,
            planner_settings,
            [torch.Generator(device).manual_seed(int(generator.integers(2**63))) for generator in generators],
            device,
        )
        while True:
            # a search that starts from the data's actions may leave the action space.
            yield np.clip(replanner.act(observe), space.low, space.high)

    return play
