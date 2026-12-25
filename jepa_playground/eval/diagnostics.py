"""Signs of collapse in [N, D] features, their principal components, and eval mode for a model."""

import contextlib
import math
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@contextlib.contextmanager
def eval_mode(model: nn.Module) -> Iterator[None]:
    """Puts a model in eval mode and, at the end, gives each of its modules the mode it had."""

    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, mode in modes:
            module.training = mode


def feature_std(features: torch.Tensor) -> tuple[float, float]:
    """Returns the (mean, minimum) over dimensions of each dimension's standard deviation across the N rows."""

    std = features.std(dim=0)  # [D]
    return std.mean().item(), std.min().item()


def effective_rank(features: torch.Tensor) -> float:
    """Returns RankMe (arXiv 2210.02885, equations 1 and 2) of [N, D] features, computed on the CPU.

    Returns:
        About k for rank k with equal singular values, 1 for identical rows, 0.0 for an all-zero matrix.
    """

    if not features.isfinite().all():
        return math.nan  # LAPACK can raise on these
    # CPU: svdvals is slow or missing on MPS. float64: the product below squares the range of the singular values.
    features = features.detach().cpu().double()
    if len(features) > 10 * features.size(1):
        # seven times faster on the tokens of a batch, and only loses values under 1e-8 of the largest.
        singular_values = torch.linalg.eigvalsh(features.T @ features).clamp_min(0).sqrt()
    else:
        singular_values = torch.linalg.svdvals(features)
    total = singular_values.sum()
    if total == 0:
        return 0.0
    return torch.special.entr(singular_values / total + 1e-7).sum().exp().item()


@torch.no_grad()
def collapse_metrics(model: Any, inputs: torch.Tensor, batch_size: int, device: torch.device) -> dict[str, float]:
    """Measures collapse of the features evaluation uses: model's `encode` in eval mode, mean-pooled over tokens.

    Args:
        model: its `encode` gives tokens [B, N, D], or [B, T, D] or [B, T, N, D] for a world model.
        inputs: what `encode` takes, on any device. Use the same ones at every step, so that only the model moves
            the numbers, and at least 2 * D of them: rankme cannot exceed their number and reads low near it.
        batch_size: how many inputs to encode at once.
        device: where the model lives.

    Returns:
        "feature_std": standard deviation over the batch, averaged over the D dimensions. VICReg's
            variance term holds this standard deviation up.
        "feature_std_min": the smallest of those D standard deviations.
        "rankme": RankMe of the pooled features [B, D], not centred, from 1 to min(B, D).
        "token_rankme": RankMe of all the tokens [B * N, D]. The same as rankme if `encode` gives one token.
    """

    with eval_mode(model):
        encoded = [model.encode(batch.to(device)).float().cpu() for batch in inputs.split(batch_size)]
    tokens = torch.cat(encoded).flatten(1, -2)  # [B, N, D]
    features = tokens.mean(dim=1)
    std, std_min = feature_std(features)
    return {
        "feature_std": std,
        "feature_std_min": std_min,
        "rankme": effective_rank(features),
        "token_rankme": effective_rank(tokens.flatten(0, 1)),
    }


def principal_components(features: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the projection onto the first count principal components and the variance ratio of every component.

    Returns:
        [F, count] float32, zero-padded if D < count, and [min(F, D)] float32.
    """

    centred = features.double() - features.double().mean(dim=0)
    _, singular, directions = torch.linalg.svd(centred, full_matrices=False)
    variance = singular.square()
    shares = variance / variance.sum() if variance.sum() > 0 else variance
    projected = centred @ directions[:count].T
    return F.pad(projected, (0, count - projected.size(1))).float(), shares.float()
