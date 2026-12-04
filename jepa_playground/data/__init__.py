"""Datasets the variants train and evaluate on, loaded by name."""

from typing import NamedTuple

from torch.utils.data import Dataset

SPLITS = ("train", "test")


class Labelled(NamedTuple):
    """A dataset of (input, class index) pairs and how many classes it has."""

    dataset: Dataset
    num_classes: int
