"""Labelled image datasets."""

import pathlib
from collections.abc import Callable, Mapping, Sequence
from types import ModuleType
from typing import Any, NamedTuple

import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision import datasets, transforms

from jepa_playground.data import IMAGENET_MEAN, IMAGENET_STD, SPLITS, Labelled, to_pixels

Channels = tuple[float, float, float]


class Source(NamedTuple):
    """Defines the source of a dataset and other known facts."""

    load: Callable[[str, bool, Callable[..., Any]], Dataset]  # (data_dir, train, transform)
    num_classes: int | None
    side: int | None  # None = the images vary in size
    mean: Channels
    std: Channels


class FakeImages(Dataset):
    """Random images with random labels, the same for an index each time it is read."""

    def __init__(self, shape: tuple[int, int, int], num_classes: int, transform: Callable[..., Any]) -> None:
        self.shape = shape
        self.num_classes = num_classes
        self.transform = transform

    def __len__(self) -> int:
        return 512

    def __getitem__(self, index: int) -> tuple[Any, int]:

        generator = torch.Generator().manual_seed(index)
        image = transforms.functional.to_pil_image(torch.randn(self.shape, generator=generator))
        label = torch.randint(0, self.num_classes, (1,), generator=generator)
        return self.transform(image), int(label)


def load_imagenette(data_dir: str, train: bool, transform: Callable[..., Any]) -> Dataset:
    """Returns the 160-pixel Imagenette, downloading it to data_dir if it is not there."""

    # torchvision refuses to download over a copy that exists.
    download = not (pathlib.Path(data_dir) / "imagenette2-160").is_dir()
    split = "train" if train else "val"
    return datasets.Imagenette(data_dir, split=split, size="160px", download=download, transform=transform)


class _FolderWithClassesOf(datasets.ImageFolder):
    """An image folder labelled with the class indices of another, so both number their classes alike."""

    def __init__(self, root: str, classes_of: str, transform: Callable[..., Any]) -> None:
        self._classes_of = classes_of
        super().__init__(root, transform=transform, allow_empty=True)

    def find_classes(self, directory: str | pathlib.Path) -> tuple[list[str], dict[str, int]]:
        classes, class_to_idx = super().find_classes(self._classes_of)
        if unknown := sorted(set(super().find_classes(directory)[0]) - set(classes)):
            raise ValueError(f"{directory} has classes that {self._classes_of} lacks: {', '.join(unknown)}.")
        return classes, class_to_idx


def load_folder(data_dir: str, train: bool, transform: Callable[..., Any]) -> Dataset:
    """Returns the images under <data_dir>/train/<class>/, or for testing under test/ or else val/.

    Test images are labelled with the train folder's class indices, so a class the test folder lacks shifts none.

    Raises:
        ValueError: if data_dir has no such folder, or the test folder has a class the train folder lacks.
    """

    names = ("train",) if train else ("test", "val")
    found = [pathlib.Path(data_dir) / name for name in names if (pathlib.Path(data_dir) / name).is_dir()]
    if not found:
        raise ValueError(
            f"data.data_dir is {data_dir!r}, which has no {' or '.join(names)} folder. "
            "data.dataset=folder reads <data_dir>/train/<class>/ and <data_dir>/test/<class>/ (or val/)."
        )
    train_folder = pathlib.Path(data_dir) / "train"
    if train or not train_folder.is_dir():
        return datasets.ImageFolder(str(found[0]), transform=transform)
    return _FolderWithClassesOf(str(found[0]), str(train_folder), transform)


# CIFAR is normalised with its own training-set statistics, the others with ImageNet's.
IMAGE_DATASETS = {
    "cifar10": Source(
        lambda data_dir, train, transform: datasets.CIFAR10(data_dir, train, transform, download=True),
        10,
        32,
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616),
    ),
    "cifar100": Source(
        lambda data_dir, train, transform: datasets.CIFAR100(data_dir, train, transform, download=True),
        100,
        32,
        (0.5071, 0.4865, 0.4409),
        (0.2673, 0.2564, 0.2762),
    ),
    "imagenette": Source(load_imagenette, 10, None, IMAGENET_MEAN, IMAGENET_STD),
    "folder": Source(load_folder, None, None, IMAGENET_MEAN, IMAGENET_STD),
}

AUGMENTATIONS: dict[str, Callable[..., nn.Module]] = {
    "random_resized_crop": transforms.RandomResizedCrop,
    "color_jitter": transforms.ColorJitter,
    "random_grayscale": transforms.RandomGrayscale,
    "gaussian_blur": transforms.GaussianBlur,
    "random_solarize": transforms.RandomSolarize,
    "random_horizontal_flip": transforms.RandomHorizontalFlip,
}
WITHOUT_P = ("color_jitter", "gaussian_blur")


def unnormalize(batch: torch.Tensor, name: str) -> torch.Tensor:
    """Returns images [B, 3, H, W] of dataset name as `load_images` makes them, back in the range 0 to 1."""

    source = IMAGE_DATASETS[name]
    return to_pixels(batch, source.mean, source.std)


def check_dataset(name: str) -> None:
    """Raise ValueError unless name is in IMAGE_DATASETS."""

    if name not in IMAGE_DATASETS:
        raise ValueError(f"data.dataset is {name!r}; use one of: {', '.join(IMAGE_DATASETS)}.")


def build_augmentations(
    spec: Mapping[str, Mapping[str, Any]], image_size: int, library: ModuleType = transforms
) -> list[nn.Module]:
    """Build transforms a config lists under data.augmentations.

    Args:
        spec: a key of AUGMENTATIONS mapped to that torchvision transform's arguments, and p for its chance.
        image_size: the side random_resized_crop crops to.
        library: where the transforms come from; torchvision.transforms.v2 gives ones that take a whole clip.

    Raises:
        ValueError: if a name is not in AUGMENTATIONS or the transform refuses its arguments.
    """

    built = []
    for name, arguments in spec.items():
        if name not in AUGMENTATIONS:
            raise ValueError(f"data.augmentations has {name!r}; use only: {', '.join(AUGMENTATIONS)}.")
        options = dict(arguments)
        if name == "random_resized_crop":
            options["size"] = image_size
        p = options.pop("p", None) if name in WITHOUT_P else None
        try:
            transform = getattr(library, AUGMENTATIONS[name].__name__)(**options)
        except (TypeError, ValueError) as error:
            raise ValueError(f"data.augmentations.{name} is {dict(arguments)!r}: {error}") from None
        built.append(transform if p is None else library.RandomApply([transform], p=p))
    return built


def load_images(
    name: str,
    data_dir: str,
    split: str,
    image_size: int | None = None,
    augmentations: Sequence[nn.Module] = (),
    fake: bool = False,
) -> Labelled:
    """
    Returns split of the image dataset name.
    If known dataset (CIFAR or IMAGENET) is not downloaded, it will be downloaded.

    Args:
        name: a key of IMAGE_DATASETS, e.g. "cifar10".
        split: "train" or "test".
        image_size: the side of the images returned; None keeps the dataset's own, if it has one.
        augmentations: random transforms applied to each image before it is sized and normalised.
        fake: 512 random images of that size and the dataset's class count instead, read from nowhere.

    Raises:
        ValueError: if name or split is unknown, or image_size is None for a dataset whose images vary in size.
    """

    check_dataset(name)
    if split not in SPLITS:
        raise ValueError(f"split is {split!r}; use one of: {', '.join(SPLITS)}.")
    source = IMAGE_DATASETS[name]
    side = image_size or source.side
    if side is None:
        raise ValueError(f"The images of {name} vary in size, so image_size must be given.")

    # resize then centre crop any image that is not already side wide; one a random crop made is left as it is.
    fit = [] if side == source.side else [transforms.Resize(side), transforms.CenterCrop(side)]
    normalize = transforms.Normalize(source.mean, source.std)
    transform = transforms.Compose([*augmentations, *fit, transforms.ToTensor(), normalize])

    if fake:
        # a folder's classes are unknown until it is read, so its fake stand-in has 10.
        num_classes = source.num_classes or 10
        return Labelled(FakeImages((3, side, side), num_classes, transform), num_classes)
    dataset = source.load(data_dir, split == "train", transform)
    return Labelled(dataset, source.num_classes or len(dataset.classes))  # type: ignore[attr-defined]


def check(config: dict[str, Any]) -> None:
    """Raises ValueError, in one line, unless data.dataset and data.augmentations are known."""

    check_dataset(config["data"]["dataset"])
    build_augmentations(config["data"]["augmentations"], config["model"]["image_size"])


def load_split(config: dict[str, Any], split: str, phase: str | None = None) -> Labelled:
    """Returns split of data.dataset without augmentation, for evaluation; phase is unused."""

    data_config = config["data"]
    return load_images(
        data_config["dataset"],
        data_config["data_dir"],
        split,
        config["model"]["image_size"],
        fake=data_config["fake_data"],
    )


def load_augmented(config: dict[str, Any]) -> Labelled:
    """Returns the training split of data.dataset with data.augmentations."""

    data_config, image_size = config["data"], config["model"]["image_size"]
    return load_images(
        data_config["dataset"],
        data_config["data_dir"],
        "train",
        image_size,
        build_augmentations(data_config["augmentations"], image_size),
        fake=data_config["fake_data"],
    )
