"""Batched environments, made by name."""

import importlib
import math
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from gymnasium.vector import SyncVectorEnv


class Env(NamedTuple):
    """An environment's module, class, state column, state entry names and step limit of a collected episode.

    goal_state is the goal a collected episode plays to, for an environment that would otherwise draw one it does
    not show.
    """

    module: str
    cls: str
    state_column: str
    state_names: tuple[str, ...] = ()
    max_steps: int = 100
    goal_state: tuple[float, ...] | None = None


ENVS = {
    "pusht": Env(
        "jepa_playground.envs.pusht",
        "PushT",
        "state",
        ("agent_x", "agent_y", "block_x", "block_y", "block_angle", "agent_vx", "agent_vy"),
        200,
        # the T on the green outline the frames show, and the agent below it.
        (256.0, 400.0, 256.0, 256.0, math.pi / 4, 0.0, 0.0),
    ),
    "reacher": Env(
        "jepa_playground.envs.reacher",
        "ReacherEnv",
        "observation",
        ("shoulder", "wrist", "to_target_x", "to_target_y", "shoulder_velocity", "wrist_velocity"),
        200,
    ),
    "toy": Env("jepa_playground.envs.toy", "ToyEnv", "state", ("x", "y")),
    "tworoom": Env("jepa_playground.envs.two_room", "TwoRoomEnv", "proprio", ("agent_x", "agent_y")),
}
# the extra that installs each package an environment may lack.
EXTRAS = {
    **dict.fromkeys(("cv2", "gymnasium", "pygame", "pymunk", "shapely"), "envs"),
    **dict.fromkeys(("dm_control", "mujoco"), "mujoco"),
}


def find(name: str) -> Env:
    """Returns the entry of ENVS with that name, or raises ValueError if there is none."""

    if name not in ENVS:
        raise ValueError(f"unknown environment {name!r}; choose from {sorted(ENVS)}")
    return ENVS[name]


def make(name: str, num_envs: int, seed: int | None = None) -> "SyncVectorEnv":
    """Returns num_envs copies of an environment behind Gymnasium's vector API, seeded and reset.

    `step` returns success as `terminated`, and a finished environment stays as it is until `reset`.
    A later `reset` is repeatable only when it is given a seed.
    `render` returns one frame [H, W, 3] per environment.
    """

    entry = find(name)
    try:
        from gymnasium.vector import AutoresetMode, SyncVectorEnv

        env_cls = getattr(importlib.import_module(entry.module), entry.cls)
    except ImportError as error:
        if error.name not in EXTRAS:
            raise
        extra = EXTRAS[error.name]
        raise ImportError(f'{name} needs the {extra} extra: pip install "jepa-playground[{extra}]"') from error
    env = SyncVectorEnv([env_cls] * num_envs, autoreset_mode=AutoresetMode.DISABLED)
    env.action_space.seed(seed)
    env.reset(seed=seed)
    return env
