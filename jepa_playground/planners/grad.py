"""Gradient planning: start from several plans and move each down the gradient of its cost."""

from collections.abc import Callable

import torch
from torch import Tensor

from jepa_playground.planners import common


def plan(
    cost_fn: Callable[[Tensor], Tensor],
    horizon: int,
    action_low: Tensor,
    action_high: Tensor,
    init: Tensor | None = None,
    generator: torch.Generator | None = None,
    *,
    num_envs: int = 1,
    samples: int = 100,
    iterations: int = 30,
    std: float | Tensor | None = None,
    lr: float = 0.1,
    weight_decay: float = 0.01,
) -> Tensor:
    """Plans by AdamW on the actions. cost_fn must be differentiable in them.

    Args:
        cost_fn: maps candidate plans [B, S, H, A] to their costs [B, S].
        horizon: actions per plan, H.
        action_low, action_high: the action range, [A]; plans are clamped to it after each step. Infinite for no limit.
        init: a plan to start from, [B, H0, A] with H0 <= H.
        generator: draws the starting plans; the global generator when omitted.
        num_envs: B when there is no init.
        samples: plans optimised side by side, S. The first starts at init, the others around it.
        iterations: optimiser steps.
        std: the spread of the starting plans; half the action range when omitted.
        lr: the learning rate.
        weight_decay: pulls actions toward zero each step; 0 gives plain Adam.

    Returns:
        The plan of each environment with the lowest final cost, [B, H, A].
    """

    start = common.initial_plan(horizon, action_low, action_high, init, num_envs)
    noise = torch.randn(len(start), samples, *start.shape[1:], generator=generator, device=start.device)
    noise[:, 0] = 0
    spread = common.initial_std(action_low, action_high, std)
    plans = (start[:, None] + spread * noise).clamp(action_low, action_high).requires_grad_()
    optimizer = torch.optim.AdamW([plans], lr=lr, weight_decay=weight_decay)
    with torch.enable_grad():
        for _ in range(iterations):
            optimizer.zero_grad()
            cost_fn(plans).sum().backward()
            optimizer.step()
            with torch.no_grad():
                plans.clamp_(action_low, action_high)
    with torch.no_grad():
        best = cost_fn(plans).argmin(dim=1)
    return plans.detach()[torch.arange(len(best)), best]
