"""Planners that search for the action sequence of lowest cost, and a random policy to read them against."""

from collections.abc import Callable

from torch import Tensor

from jepa_playground.planners import cem, grad, icem, mppi, random_policy

PLANNERS: dict[str, Callable[..., Tensor]] = {
    "cem": cem.plan,
    "icem": icem.plan,
    "mppi": mppi.plan,
    "grad": grad.plan,
    "random": random_policy.plan,
}
