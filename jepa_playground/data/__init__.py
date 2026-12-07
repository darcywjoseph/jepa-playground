"""Datasets the variants train and evaluate on, loaded by name."""

from typing import NamedTuple

from torch.utils.data import Dataset

from jepa_playground.data.episodes import load_episodes

__all__ = ["IMAGENET_MEAN", "IMAGENET_STD", "SPLITS", "Labelled", "load_episodes"]

SPLITS = ("train", "test")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Labelled(NamedTuple):
    """A dataset of (input, class index) pairs and how many classes it has."""

    dataset: Dataset
    num_classes: int
