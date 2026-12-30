"""Model-predictive path integral control: sample plans and average the best, weighted by how low their cost is."""

from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from jepa_playground.planners import common


@torch.no_grad()
def plan(
    cost_fn: Callable[[Tensor], Tensor],
    horizon: int,
    action_low: Tensor,
    action_high: Tensor,
    init: Tensor | None,
    generators: Sequence[torch.Generator],
    *,
    num_envs: int = 1,
    samples: int = 300,
    topk: int = 30,
    iterations: int = 30,
    std: float | Tensor | None = None,
    temperature: float = 0.5,
) -> Tensor:
    """Plans by MPPI, averaging the best sampled plans by how low their cost is.

    The costs of the averaged plans are scaled to run from 0 to 1 before they are weighted, as in PI^2 (Theodorou et
    al., 2010), and the spread is refitted with the same weights as the mean, as in TD-MPC (Hansen et al., 2022).

    Args:
        cost_fn: maps candidate plans [B, S, H, A] to their costs [B, S].
        horizon: actions per plan, H.
        action_low, action_high: the action range, [A]; candidates are clamped to it. Infinite for no limit.
        init: a plan to start from, [B, H0, A] with H0 <= H, or None.
        generators: one for each environment, to draw its candidates with.
        num_envs: B when there is no init.
        samples: candidates per iteration, S. The first is always the current mean.
        topk: how many of the best candidates are averaged.
        iterations: rounds of sampling and averaging.
        std: the spread to sample with at first; half the action range when omitted.
        temperature: how even the weights are; the worst of the topk weighs exp(-1 / temperature) of the best.

    Returns:
        The final weighted mean, [B, H, A].
    """

    if temperature <= 0:
        raise ValueError(f"temperature is {temperature}. Set it above 0; a small one weighs the best plan alone.")
    mean = common.initial_plan(horizon, action_low, action_high, init, num_envs)
    spread = common.initial_std(action_low, action_high, std).expand_as(mean)
    for _ in range(iterations):
        noise = common.noise((samples, *mean.shape[1:]), generators, mean.device)
        plans = (mean[:, None] + spread[:, None] * noise).clamp(action_low, action_high)
        plans[:, 0] = mean
        best, costs = common.lowest(plans, cost_fn(plans), topk)
        gaps = costs - costs[:, :1]  # [B, topk]
        gaps = gaps / gaps[:, -1:].clamp(min=torch.finfo(gaps.dtype).tiny)  # avoids 0 / 0 where all costs are equal
        weights = torch.softmax(-gaps / temperature, dim=1)[:, :, None, None]
        mean = (weights * best).sum(dim=1)
        spread = (weights * (best - mean[:, None]).square()).sum(dim=1).sqrt()
    # rounding can put an average of candidates at the limit just past it.
    return mean.clamp(action_low, action_high)
