"""The cross-entropy method: sample plans, keep the best, refit the Gaussian they are sampled from."""

from collections.abc import Callable

import torch
from torch import Tensor

from jepa_playground.planners import common


@torch.no_grad()
def plan(
    cost_fn: Callable[[Tensor], Tensor],
    horizon: int,
    action_low: Tensor,
    action_high: Tensor,
    init: Tensor | None = None,
    generator: common.Generators = None,
    *,
    num_envs: int = 1,
    samples: int = 300,
    topk: int = 30,
    iterations: int = 30,
    std: float | Tensor | None = None,
    momentum_mean: float = 0.0,
    momentum_std: float = 0.0,
) -> Tensor:
    """Plans by the cross-entropy method.

    Args:
        cost_fn: maps candidate plans [B, S, H, A] to their costs [B, S].
        horizon: actions per plan, H.
        action_low, action_high: the action range, [A]; candidates are clamped to it. Infinite for no limit.
        init: a plan to start from, [B, H0, A] with H0 <= H.
        generator: draws the candidates, one for all environments or one each; the global one when omitted.
        num_envs: B when there is no init.
        samples: candidates per iteration, S. The first is always the current mean.
        topk: how many of the best candidates the Gaussian is refitted to.
        iterations: rounds of sampling and refitting.
        std: the spread to sample with at first; half the action range when omitted.
        momentum_mean, momentum_std: how much of the old mean and spread each refit keeps.

    Returns:
        The mean of the final Gaussian, [B, H, A].
    """

    mean = common.initial_plan(horizon, action_low, action_high, init, num_envs)
    spread = common.initial_std(action_low, action_high, std).expand_as(mean)
    for _ in range(iterations):
        noise = common.noise((len(mean), samples, *mean.shape[1:]), generator, mean.device)
        plans = (mean[:, None] + spread[:, None] * noise).clamp(action_low, action_high)
        plans[:, 0] = mean
        best, _ = common.lowest(plans, cost_fn(plans), topk)
        mean = momentum_mean * mean + (1 - momentum_mean) * best.mean(dim=1)
        spread = momentum_std * spread + (1 - momentum_std) * best.std(dim=1, correction=0)
    # rounding can put an average of candidates at the limit just past it.
    return mean.clamp(action_low, action_high)
