"""Datasets."""

import hashlib
from collections.abc import Iterable
from typing import NamedTuple

import torch
from torch.utils.data import Dataset

SPLITS = ("train", "test")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Labelled(NamedTuple):
    """A dataset of (input, class index) pairs and how many classes it has."""

    dataset: Dataset
    num_classes: int


def hold_out(names: Iterable[str], test_fraction: float) -> torch.Tensor:
    """Returns a bool mask [N] of the names to keep from training, about test_fraction of them.

    Each is placed by its name alone, so it stays on its side when names are added.
    """

    # a number in [0, 1) from the name, the same in every process.
    draws = [int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") / 2**64 for name in names]
    return torch.tensor(draws, dtype=torch.float64) < test_fraction


def to_pixels(
    batch: torch.Tensor, mean: tuple[float, ...] = IMAGENET_MEAN, std: tuple[float, ...] = IMAGENET_STD
) -> torch.Tensor:
    """Returns normalised images [..., 3, H, W] back in the range 0 to 1, or uint8 ones scaled to it."""

    if batch.dtype == torch.uint8:
        return batch / 255
    scale, shift = (torch.tensor(channels, device=batch.device).view(3, 1, 1) for channels in (std, mean))
    return (batch * scale + shift).clamp(0, 1)


def normalised(frames: torch.Tensor) -> torch.Tensor:
    """Returns uint8 images [..., 3, H, W] as float32 with the ImageNet mean and std taken out; others as given."""

    if frames.dtype != torch.uint8:
        return frames
    mean, std = (frames.new_tensor(v, dtype=torch.float32)[:, None, None] for v in (IMAGENET_MEAN, IMAGENET_STD))
    return (frames / 255 - mean) / std
