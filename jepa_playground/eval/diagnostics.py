"""Spread and effective rank of [N, D] features, as signs of representation collapse."""

import torch
from torch import nn

from jepa_playground.utils import training_utils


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

    with training_utils.eval_mode(encoder):
        embeddings = encoder(inputs).mean(dim=1)  # [B, N, D] -> [B, D]
    std, std_min = feature_std(embeddings)
    return {"emb_std": std, "emb_std_min": std_min, "emb_rank": effective_rank(embeddings)}
