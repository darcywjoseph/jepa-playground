"""Datasets."""

from typing import NamedTuple

import torch
from torch.utils.data import Dataset

from jepa_playground.data.episodes import load_episodes

__all__ = ["IMAGENET_MEAN", "IMAGENET_STD", "SPLITS", "Labelled", "load_episodes", "to_pixels"]

SPLITS = ("train", "test")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Labelled(NamedTuple):
    """A dataset of (input, class index) pairs and how many classes it has."""

    dataset: Dataset
    num_classes: int


def to_pixels(
    batch: torch.Tensor, mean: tuple[float, ...] = IMAGENET_MEAN, std: tuple[float, ...] = IMAGENET_STD
) -> torch.Tensor:
    """Returns normalised images [..., 3, H, W] back in the range 0 to 1, or uint8 ones scaled to it."""

    if batch.dtype == torch.uint8:
        return batch / 255
    scale, shift = (torch.tensor(channels, device=batch.device).view(3, 1, 1) for channels in (std, mean))
    return (batch * scale + shift).clamp(0, 1)
