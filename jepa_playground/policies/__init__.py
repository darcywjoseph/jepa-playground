"""Policies that act in an environment to collect episodes, made by name."""

from collections.abc import Callable, Sequence
from typing import Any

from jepa_playground.policies import expert, planner, random_policy
from jepa_playground.policies.common import Policy, add_noise

# each takes the name of the environment the policy will act in.
POLICIES: dict[str, Callable[..., Policy]] = {
    "expert": expert.make,
    "planner": planner.make,
    "random": random_policy.make,
}
# the policies that have settings of their own, which they take next, as key=value strings.
CONFIGURABLE = ("planner",)


def chosen_settings(name: str, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """Returns the settings of its own that the named policy acts on, the defaults among them."""

    return planner.chosen_settings(overrides) if name in CONFIGURABLE else {}


def make(name: str, env_name: str, noise: float = 0.0, overrides: Sequence[str] = ()) -> Policy:
    """Returns the named policy for the named environment.

    Args:
        name: a key of POLICIES.
        env_name: a key of jepa_playground.envs.ENVS.
        noise: the standard deviation of Gaussian noise added to each action, as a share of the action range. The
            result is clipped to the action space. 0 adds none.
        overrides: key=value settings of the policy's own; see the make function of its module.

    Raises:
        FileNotFoundError: if a file the policy needs is missing.
        ValueError: if there is no such policy, it cannot act in that environment, it refuses a setting, or noise is
            negative or not finite.
    """

    if name not in POLICIES:
        raise ValueError(f"unknown policy {name!r}; choose from {sorted(POLICIES)}")
    if not 0 <= noise < float("inf"):
        raise ValueError(f"noise must be a finite number of at least 0, not {noise}")
    if name in CONFIGURABLE:
        policy = POLICIES[name](env_name, overrides)
    elif overrides:
        raise ValueError(f"policy {name} takes no setting {overrides[0].partition('=')[0]!r}")
    else:
        policy = POLICIES[name](env_name)
    return add_noise(policy, noise) if noise else policy
