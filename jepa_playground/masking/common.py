"""Helpers shared by the block and tube mask collators."""

import torch
from torch import Tensor


def stack_indices(masks: list[Tensor]) -> Tensor:
    """Returns the indices set in each mask, [B, K]. K is the smallest count and a larger mask keeps a random K."""

    rows = [mask.nonzero().squeeze(-1) for mask in masks]
    keep = min(len(row) for row in rows)
    return torch.stack([row[torch.randperm(len(row))[:keep]].sort().values for row in rows])
