"""Scripted policies that know the environment's state and its goal, one per environment."""

from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from jepa_playground.policies.common import Policy

if TYPE_CHECKING:
    from gymnasium.vector import SyncVectorEnv


def make(env_name: str) -> Policy:
    """Returns the expert of the named environment, or raises ValueError if it has none."""

    if env_name not in EXPERTS:
        raise ValueError(f"{env_name} has no expert policy; the environments that have one are {sorted(EXPERTS)}")
    action = EXPERTS[env_name]

    def play(env: "SyncVectorEnv", generators: Sequence[np.random.Generator]) -> Iterator[np.ndarray]:
        while True:
            yield np.stack([action(single.unwrapped) for single in env.envs]).astype(np.float32)

    return play


def _pusht(env: Any) -> np.ndarray:
    # imported here because it needs a package of the envs extra.
    from jepa_playground.policies import pusht_expert

    return pusht_expert.act(env)


def _toy(env: Any) -> np.ndarray:
    """Moves straight at the goal."""

    return np.clip((env.goal_state - env.state).numpy(), env.action_space.low, env.action_space.high)


def _two_room(env: Any) -> np.ndarray:
    """Moves straight at the goal, or at the door while the goal is in the other room."""

    position, goal = env.agent_position.numpy(), env.target_position.numpy()
    speed = env.variation_space["agent"]["speed"].value.item()  # pixels an action of length 1 moves
    waypoint = goal
    if (position[0] < env.wall_pos) != (goal[0] < env.wall_pos):
        # a step beyond the middle of the wall: turning to the goal any earlier runs into the side of the door.
        beyond = speed if goal[0] > position[0] else -speed
        waypoint = np.array([env.wall_pos + beyond, env.door_positions[0]])
    move = waypoint - position
    return move / max(speed, np.linalg.norm(move))


EXPERTS: dict[str, Callable[[Any], np.ndarray]] = {"pusht": _pusht, "toy": _toy, "tworoom": _two_room}
