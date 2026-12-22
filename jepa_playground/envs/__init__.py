"""Batched environments, made by name."""

import importlib
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from gymnasium.vector import SyncVectorEnv


class Env(NamedTuple):
    """An environment's module, class, state column, state entry names and step limit of a collected episode."""

    module: str
    cls: str
    state_column: str
    state_names: tuple[str, ...] = ()
    max_steps: int = 100


ENVS = {
    "pusht": Env(
        "jepa_playground.envs.pusht",
        "PushT",
        "state",
        ("agent_x", "agent_y", "block_x", "block_y", "block_angle", "agent_vx", "agent_vy"),
        200,
    ),
    "toy": Env("jepa_playground.envs.toy", "ToyEnv", "state", ("x", "y")),
    "tworoom": Env("jepa_playground.envs.two_room", "TwoRoomEnv", "proprio", ("agent_x", "agent_y")),
}
EXTRA_MODULES = ("cv2", "gymnasium", "pygame", "pymunk", "shapely")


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
        if error.name not in EXTRA_MODULES:
            raise
        raise ImportError(f'{name} needs the envs extra: pip install "jepa-playground[envs]"') from error
    env = SyncVectorEnv([env_cls] * num_envs, autoreset_mode=AutoresetMode.DISABLED)
    env.action_space.seed(seed)
    env.reset(seed=seed)
    return env
