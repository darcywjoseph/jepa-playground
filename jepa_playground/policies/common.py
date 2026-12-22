"""What a policy is, and noise for any of them."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

if TYPE_CHECKING:
    from gymnasium.vector import SyncVectorEnv


class Policy(Protocol):
    """Chooses the next action of every copy of a batched environment."""

    def __call__(self, env: "SyncVectorEnv", generators: Sequence[np.random.Generator]) -> np.ndarray:
        """Returns actions, float32 [N, A], for the current step of the N copies of env.

        Copy i draws its random numbers from generators[i] alone, so its episode does not depend on the other copies.
        """
        ...


def add_noise(policy: Policy, scale: float) -> Policy:
    """Returns policy with Gaussian noise on its actions, which stay inside the action space.

    The noise's standard deviation is scale times the width of the action range, high - low.
    """

    def noisy(env: "SyncVectorEnv", generators: Sequence[np.random.Generator]) -> np.ndarray:
        space: Any = env.single_action_space
        noise = np.stack([generator.normal(size=space.shape) for generator in generators])
        actions = policy(env, generators) + scale * (space.high - space.low) * noise
        return np.clip(actions, space.low, space.high).astype(np.float32)

    return noisy
