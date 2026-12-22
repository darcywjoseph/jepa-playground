"""A random policy: plans drawn without looking at their cost."""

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
    std: float | Tensor | None = None,
) -> Tensor:
    """Draws one plan from a Gaussian around init and never calls cost_fn.

    Args:
        cost_fn: unused; taken so the policy is called as every planner is.
        horizon: actions per plan, H.
        action_low, action_high: the action range, [A]; the plan is clamped to it. Infinite for no limit.
        init: the centre of the draw, [B, H0, A] with H0 <= H.
        generator: draws the plan, one for all environments or one each; the global one when omitted.
        num_envs: B when there is no init.
        std: the spread of the draw; half the action range when omitted.

    Returns:
        The plan, [B, H, A].
    """

    mean = common.initial_plan(horizon, action_low, action_high, init, num_envs)
    spread = common.initial_std(action_low, action_high, std).expand_as(mean)
    noise = common.noise(mean.shape, generator, mean.device)
    return (mean + spread * noise).clamp(action_low, action_high)
