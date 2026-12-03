"""Labelled image datasets by name, each normalised with its own training-set statistics."""

from collections.abc import Sequence
from typing import NamedTuple

from torch import nn
from torch.utils.data import Dataset
from torchvision import datasets, transforms

# name -> (torchvision class, number of classes, image side, per-channel mean and std over every training pixel)
IMAGE_DATASETS = {
    "cifar10": (datasets.CIFAR10, 10, 32, (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": (datasets.CIFAR100, 100, 32, (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}
SPLITS = ("train", "test")


class Labelled(NamedTuple):
    """A dataset of (input, class index) pairs and how many classes it has."""

    dataset: Dataset
    num_classes: int


def check_dataset(name: str) -> None:
    """Raises ValueError, in one line, unless name is in IMAGE_DATASETS."""

    if name not in IMAGE_DATASETS:
        raise ValueError(f"data.dataset is {name!r}; use one of: {', '.join(IMAGE_DATASETS)}.")


def load_images(
    name: str, data_dir: str, split: str, augmentations: Sequence[nn.Module] = (), fake: bool = False
) -> Labelled:
    """Returns split of the image dataset name, downloading it to data_dir if it is not there.

    Args:
        name: a key of IMAGE_DATASETS, e.g. "cifar10".
        split: "train" or "test".
        augmentations: random transforms applied to each image before it is normalised.
        fake: 512 random images of the dataset's size and class count instead, read from nowhere.

    Raises:
        ValueError: if name or split is unknown.
    """

    check_dataset(name)
    if split not in SPLITS:
        raise ValueError(f"split is {split!r}; use one of: {', '.join(SPLITS)}.")
    source, num_classes, side, mean, std = IMAGE_DATASETS[name]
    transform = transforms.Compose([*augmentations, transforms.ToTensor(), transforms.Normalize(mean, std)])

    if fake:
        return Labelled(datasets.FakeData(512, (3, side, side), num_classes, transform=transform), num_classes)
    return Labelled(source(data_dir, train=split == "train", download=True, transform=transform), num_classes)
