"""Signs of collapse in [N, D] features, their principal components, and eval mode for a model."""

import contextlib
from collections.abc import Iterator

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
    """Returns exp of the entropy of the normalised singular values of [N, D] features (RankMe), computed on the CPU.

    Returns:
        k for rank k with equal singular values, 1.0 for identical rows, 0.0 for an all-zero matrix.
    """

    # CPU: svdvals is slow or missing on MPS. float64: in float32, identical rows get rank 1 + 5e-7.
    singular_values = torch.linalg.svdvals(features.detach().cpu().double())
    total = singular_values.sum()
    if total == 0:
        return 0.0
    return torch.special.entr(singular_values / total).sum().exp().item()


@torch.no_grad()
def embedding_diagnostics(encoder: nn.Module, inputs: torch.Tensor) -> dict[str, float]:
    """Returns emb_std, emb_std_min and emb_rank of the batch's mean-pooled embeddings; rank is at most min(B, D).

    The encoder runs in eval mode and is given back in the mode it had.
    """

    with eval_mode(encoder):
        embeddings = encoder(inputs).mean(dim=1)
    std, std_min = feature_std(embeddings)
    return {"emb_std": std, "emb_std_min": std_min, "emb_rank": effective_rank(embeddings)}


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
