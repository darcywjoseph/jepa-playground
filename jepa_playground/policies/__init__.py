"""Policies that act in an environment to collect episodes, made by name."""

from collections.abc import Callable

from jepa_playground.policies import expert, random_policy
from jepa_playground.policies.common import Policy, add_noise

# each takes the name of the environment the policy will act in.
POLICIES: dict[str, Callable[[str], Policy]] = {"expert": expert.make, "random": random_policy.make}


def make(name: str, env_name: str, noise: float = 0.0) -> Policy:
    """Returns the named policy for the named environment.

    Args:
        name: a key of POLICIES.
        env_name: a key of jepa_playground.envs.ENVS.
        noise: the standard deviation of Gaussian noise added to each action, as a share of the action range. The
            result is clipped to the action space. 0 adds none.

    Raises:
        ValueError: if there is no such policy, it cannot act in that environment, or noise is negative or not finite.
    """

    if name not in POLICIES:
        raise ValueError(f"unknown policy {name!r}; choose from {sorted(POLICIES)}")
    if not 0 <= noise < float("inf"):
        raise ValueError(f"noise must be a finite number of at least 0, not {noise}")
    policy = POLICIES[name](env_name)
    return add_noise(policy, noise) if noise else policy
