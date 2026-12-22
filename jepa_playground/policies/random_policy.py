"""A random policy: actions drawn evenly from the action space."""

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from jepa_playground.policies.common import Policy

if TYPE_CHECKING:
    from gymnasium.vector import SyncVectorEnv


def make(env_name: str) -> Policy:
    """Returns the policy, which is the same for every environment."""

    return _play


def _play(env: "SyncVectorEnv", generators: Sequence[np.random.Generator]) -> Iterator[np.ndarray]:
    space: Any = env.single_action_space
    while True:
        yield np.stack([generator.uniform(space.low, space.high) for generator in generators]).astype(np.float32)
