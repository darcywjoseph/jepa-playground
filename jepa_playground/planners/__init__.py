"""Planners that search for the action sequence of lowest cost, chosen by name."""

from collections.abc import Callable

from torch import Tensor

from jepa_playground.planners import cem, grad, icem, mppi

PLANNERS: dict[str, Callable[..., Tensor]] = {"cem": cem.plan, "icem": icem.plan, "mppi": mppi.plan, "grad": grad.plan}
