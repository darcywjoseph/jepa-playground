"""Planners that search for the action sequence of lowest cost, chosen by name."""

from jepa_playground.planners import cem, grad, icem, mppi

PLANNERS = {"cem": cem.plan, "icem": icem.plan, "mppi": mppi.plan, "grad": grad.plan}
