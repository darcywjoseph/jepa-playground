"""What every planner starts from and how the sampling planners pick their best plans."""

from collections.abc import Sequence

import torch
from torch import Tensor

# one stream for the whole batch, one for each environment, or torch's global one.
Generators = torch.Generator | Sequence[torch.Generator] | None


def noise(shape: tuple[int, ...], generator: Generators, device: torch.device) -> Tensor:
    """Draws standard normal noise, [B, ...]. With a generator per environment, row b comes from the b-th alone."""

    if generator is None or isinstance(generator, torch.Generator):
        return torch.randn(shape, generator=generator, device=device)
    return torch.stack([torch.randn(shape[1:], generator=own, device=device) for own in generator])


def initial_plan(horizon: int, action_low: Tensor, action_high: Tensor, init: Tensor | None, num_envs: int) -> Tensor:
    """Returns the plan to start from, [B, H, A]: init, then the middle of the action range for the steps it lacks.

    Args:
        action_low, action_high: the action range, [A]. An unbounded dimension starts at 0.
        init: a plan from an earlier call, [B, H0, A] with H0 <= H. It sets B.
        num_envs: B when there is no init.
    """

    middle = ((action_low + action_high) / 2).nan_to_num(0.0)
    plan = middle.expand(num_envs if init is None else len(init), horizon, -1).clone()
    if init is not None:
        plan[:, : init.size(1)] = init
    return plan


def initial_std(action_low: Tensor, action_high: Tensor, std: float | Tensor | None) -> Tensor:
    """Returns the spread to sample with at first, [A]: std, or half the action range (1 where it is unbounded)."""

    if std is None:
        return ((action_high - action_low) / 2).nan_to_num(posinf=1.0)
    return torch.as_tensor(std, dtype=action_low.dtype, device=action_low.device).expand_as(action_low)


def lowest(plans: Tensor, costs: Tensor, topk: int) -> tuple[Tensor, Tensor]:
    """Returns the topk plans of each environment with the lowest cost, best first, and their costs.

    Args:
        plans: [B, S, H, A].
        costs: [B, S].

    Returns:
        (plans [B, topk, H, A], costs [B, topk]).

    Raises:
        ValueError: if topk is above S.
    """

    if topk > costs.size(1):
        raise ValueError(f"topk is {topk}, but samples is {costs.size(1)}. Set topk to at most samples.")
    values, indices = costs.topk(topk, dim=1, largest=False)
    return plans.gather(1, indices[:, :, None, None].expand(-1, -1, *plans.shape[2:])), values
