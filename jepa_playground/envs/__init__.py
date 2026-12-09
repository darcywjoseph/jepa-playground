"""Batched environments, made by name."""

import importlib
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from gymnasium.vector import SyncVectorEnv


class Env(NamedTuple):
    """Where an environment's class lives, and the dataset column that holds its state."""

    module: str
    cls: str
    state_column: str


ENVS = {
    "pusht": Env("jepa_playground.envs.pusht", "PushT", "state"),
    "toy": Env("jepa_playground.envs.toy", "ToyEnv", "state"),
    "tworoom": Env("jepa_playground.envs.two_room", "TwoRoomEnv", "proprio"),
}
EXTRA_MODULES = ("cv2", "gymnasium", "pygame", "pymunk", "shapely")


def make(name: str, num_envs: int, seed: int | None = None) -> "SyncVectorEnv":
    """Returns num_envs copies of an environment behind Gymnasium's vector API, seeded and reset.

    `step` returns success as `terminated`, and a finished environment stays as it is until `reset`.
    A later `reset` is repeatable only when it is given a seed.
    `render` returns one frame [H, W, 3] per environment.
    """

    if name not in ENVS:
        raise ValueError(f"unknown environment {name!r}; choose from {sorted(ENVS)}")
    entry = ENVS[name]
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
