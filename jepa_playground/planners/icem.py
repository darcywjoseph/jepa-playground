"""iCEM: the cross-entropy method with noise that is smooth in time and with the best plans carried over."""

from collections.abc import Callable

import torch
from torch import Tensor

from jepa_playground.planners import common


def colored_noise(
    shape: tuple[int, ...], horizon: int, beta: float, generator: common.Generators, device: torch.device
) -> Tensor:
    """Draws unit-variance noise over horizon steps whose power falls with frequency as 1 / f^beta.

    beta 0 is white noise; the higher it is, the more slowly the noise changes from one step to the next.

    Returns:
        [*shape, horizon].
    """

    frequencies = torch.fft.rfftfreq(horizon, device=device).clamp(min=1 / horizon)
    scale = frequencies ** (-beta / 2)  # [K]
    parts = common.noise((*shape, len(scale), 2), generator, device)
    # the lowest frequency and, for an even horizon, the highest appear once in the signal and only as a real
    # number; every other appears twice. Scaling those two by sqrt(2) gives each frequency the power its scale asks.
    once = torch.zeros_like(scale, dtype=torch.bool)
    once[0] = True
    once[-1] |= horizon % 2 == 0
    scale = torch.where(once, scale * 2**0.5, scale)
    noise = torch.fft.irfft(scale * torch.view_as_complex(parts), n=horizon)
    power = torch.where(once, scale**2, 4 * scale**2).sum()
    return noise * horizon / power.sqrt()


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
    noise_beta: float = 2.0,
    momentum: float = 0.1,
    keep: int = 5,
) -> Tensor:
    """Plans by iCEM, the cross-entropy method with noise smooth in time and the best plans carried over.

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
        noise_beta: how smooth the noise is in time; see colored_noise.
        momentum: how much of the old mean and spread each refit keeps.
        keep: how many of the best candidates of one iteration are candidates of the next.

    Returns:
        The mean of the final Gaussian, [B, H, A].

    Raises:
        ValueError: if keep is not below samples, or topk is above samples.
    """

    if keep >= samples:
        raise ValueError(f"keep is {keep}, but samples is {samples}. Set keep below samples.")
    mean = common.initial_plan(horizon, action_low, action_high, init, num_envs)
    spread = common.initial_std(action_low, action_high, std).expand_as(mean)
    best = mean[:, None, :0].transpose(1, 2)  # no plans yet: [B, 0, H, A]
    for _ in range(iterations):
        noise = colored_noise((len(mean), samples, mean.size(-1)), horizon, noise_beta, generator, mean.device)
        plans = mean[:, None] + spread[:, None] * noise.transpose(-1, -2)
        plans[:, 0] = mean
        kept = best[:, :keep]
        plans[:, 1 : 1 + kept.size(1)] = kept
        plans = plans.clamp(action_low, action_high)
        best, _ = common.lowest(plans, cost_fn(plans), topk)
        mean = momentum * mean + (1 - momentum) * best.mean(dim=1)
        spread = momentum * spread + (1 - momentum) * best.std(dim=1, correction=0)
    # rounding can put an average of candidates at the limit just past it.
    return mean.clamp(action_low, action_high)
