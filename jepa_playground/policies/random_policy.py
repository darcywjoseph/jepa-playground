"""A random policy: actions drawn evenly from the action space."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from jepa_playground.policies.common import Policy

if TYPE_CHECKING:
    from gymnasium.vector import SyncVectorEnv


def make(env_name: str) -> Policy:
    """Returns the policy, which is the same for every environment."""

    return _act


def _act(env: "SyncVectorEnv", generators: Sequence[np.random.Generator]) -> np.ndarray:
    space: Any = env.single_action_space
    return np.stack([generator.uniform(space.low, space.high) for generator in generators]).astype(np.float32)
