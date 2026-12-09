"""Batched environments, made by name."""

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gymnasium.vector import SyncVectorEnv

# name: (module, class, the dataset column the environment's state setters take).
ENVS = {
    "pusht": ("jepa_playground.envs.pusht", "PushT", "state"),
    "toy": ("jepa_playground.envs.toy", "ToyEnv", "state"),
    "tworoom": ("jepa_playground.envs.two_room", "TwoRoomEnv", "proprio"),
}
# the modules the packages of the envs extra install.
EXTRA_MODULES = ("cv2", "gymnasium", "pygame", "pymunk", "shapely")


def make(name: str, num_envs: int, seed: int | None = None) -> "SyncVectorEnv":
    """Returns num_envs copies of an environment behind Gymnasium's vector API, seeded and reset.

    `step` returns success as `terminated`, and a finished environment stays as it is until `reset`.
    A later `reset` is repeatable only when it is given a seed.
    `render` returns one frame [H, W, 3] per environment.
    """

    if name not in ENVS:
        raise ValueError(f"unknown environment {name!r}; choose from {sorted(ENVS)}")
    module, cls, _ = ENVS[name]
    try:
        from gymnasium.vector import AutoresetMode, SyncVectorEnv

        env_cls = getattr(importlib.import_module(module), cls)
    except ImportError as error:
        if error.name not in EXTRA_MODULES:
            raise
        raise ImportError(f'{name} needs the envs extra: pip install "jepa-playground[envs]"') from error
    env = SyncVectorEnv([env_cls] * num_envs, autoreset_mode=AutoresetMode.DISABLED)
    env.action_space.seed(seed)
    env.reset(seed=seed)
    return env
