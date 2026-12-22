"""Helpers shared by the block and tube mask collators."""

import math

import torch
from torch import Tensor


def stack_indices(masks: list[Tensor]) -> Tensor:
    """Returns the indices set in each mask, [B, K]. K is the smallest count and a larger mask keeps a random K."""

    rows = [mask.nonzero().squeeze(-1) for mask in masks]
    keep = min(len(row) for row in rows)
    return torch.stack([row[torch.randperm(len(row))[:keep]].sort().values for row in rows])


def uniform(low: float, high: float) -> float:
    """Returns a random float drawn uniformly from the range [low, high]."""

    return low + torch.rand(1).item() * (high - low)


def block_size(area: float, aspect_ratio: tuple[float, float], largest: int) -> tuple[int, int]:
    """Returns a (height, width) in patches of about area, each side from 1 to largest, at a random aspect ratio."""

    ratio = uniform(*aspect_ratio)
    height = round(math.sqrt(area * ratio))
    width = round(math.sqrt(area / ratio))
    return max(min(height, largest), 1), max(min(width, largest), 1)


def block(grid_size: int, height: int, width: int) -> Tensor:
    """Returns a [grid, grid] bool mask with one height by width block at a random position."""

    top = torch.randint(0, grid_size - height + 1, (1,)).item()
    left = torch.randint(0, grid_size - width + 1, (1,)).item()
    mask = torch.zeros(grid_size, grid_size, dtype=torch.bool)
    mask[top : top + height, left : left + width] = True
    return mask
