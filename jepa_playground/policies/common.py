"""What a policy is, and noise for any of them."""

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

if TYPE_CHECKING:
    from gymnasium.vector import SyncVectorEnv


class Policy(Protocol):
    """Plays episodes in the copies of a batched environment, one in each, side by side."""

    def __call__(self, env: "SyncVectorEnv", generators: Sequence[np.random.Generator]) -> Iterator[np.ndarray]:
        """Yields actions, float32 [N, A], for the N copies of env as they are when the next ones are asked for.

        One call plays one batch of episodes from their reset, so what a policy remembers lives in the call.
        Copy i draws its random numbers from generators[i] alone, so its episode does not depend on the other copies.
        """
        ...


def add_noise(policy: Policy, scale: float) -> Policy:
    """Returns policy with Gaussian noise on its actions, which stay inside the action space.

    The noise's standard deviation is scale times the width of the action range, high - low.
    """

    def noisy(env: "SyncVectorEnv", generators: Sequence[np.random.Generator]) -> Iterator[np.ndarray]:
        space: Any = env.single_action_space
        played = policy(env, generators)
        while True:
            noise = np.stack([generator.normal(size=space.shape) for generator in generators])
            actions = next(played) + scale * (space.high - space.low) * noise
            yield np.clip(actions, space.low, space.high).astype(np.float32)

    return noisy
