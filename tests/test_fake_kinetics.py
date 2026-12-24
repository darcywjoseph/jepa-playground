"""Tests for the fake Kinetics-400 dataset used by the smoke tests."""

import pathlib
from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from torch import nn
from torchvision.transforms import v2

from jepa_playground.data import SPLITS, video

# (num_frames, size, frameskip, augmentations, output size): bare clips, and a crop and flip as in training.
SETTINGS = [
    pytest.param(4, 16, 4, lambda: [], 16, id="bare"),
    pytest.param(
        6, 64, 2, lambda: [v2.RandomResizedCrop(32, scale=(0.3, 1.0)), v2.RandomHorizontalFlip()], 32, id="crop_flip"
    ),
]


def items_under_seed(dataset: video.VideoClips, seed: int) -> list[tuple[torch.Tensor, int]]:
    torch.manual_seed(seed)
    return [dataset[i] for i in range(len(dataset))]


def load(
    data_dir: pathlib.Path, split: str, num_frames: int, frameskip: int, size: int, *args: Any, **kwargs: Any
) -> video.VideoClips:
    """The shipped dataset and held-out fraction; the rest as load_videos takes it."""

    labelled = video.load_videos("kinetics400", str(data_dir), split, num_frames, frameskip, size, 0.1, *args, **kwargs)
    return cast(video.VideoClips, labelled.dataset)


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize(("num_frames", "size", "frameskip", "augmentations", "output_size"), SETTINGS)
def test_fake_clips_are_served_exactly_as_the_real_loader_serves_the_same_videos(
    tmp_path: pathlib.Path,
    split: str,
    num_frames: int,
    size: int,
    frameskip: int,
    augmentations: Callable[[], list[nn.Module]],
    output_size: int,
) -> None:
    every = video.FakeVideoClips(num_frames, size, "train", test_fraction=None)  # holds nothing out
    fake = load(tmp_path / "missing", split, num_frames, frameskip, size, augmentations(), fake=True)
    # The real loader reads a cache named after size and stride, so it never decodes anything here.
    names = [f"fake_{index}" for index in range(len(every))]  # the names of the fake videos, so the split is theirs.
    torch.save(
        {"frames": every.frames, "labels": every.labels, "names": names, "classes": every.classes},
        tmp_path / f"cache_{size}px_stride{frameskip}_{video.CACHE_VERSION}.pt",
    )
    real = load(tmp_path, split, num_frames, frameskip, size, augmentations())

    assert len(fake) == len(real) == {"train": 17, "test": 3}[split]
    for (fake_clip, fake_label), (real_clip, real_label) in zip(
        items_under_seed(fake, 0), items_under_seed(real, 0), strict=True
    ):
        assert torch.equal(fake_clip, real_clip)
        assert fake_label == real_label


@pytest.mark.parametrize(("num_frames", "size", "frameskip", "augmentations", "output_size"), SETTINGS)
def test_fake_clips_have_the_promised_shape_dtype_label_and_normalised_range(
    tmp_path: pathlib.Path,
    num_frames: int,
    size: int,
    frameskip: int,
    augmentations: Callable[[], list[nn.Module]],
    output_size: int,
) -> None:
    dataset = load(tmp_path / "missing", "train", num_frames, frameskip, size, augmentations(), fake=True)
    mean, std = torch.tensor(video.IMAGENET_MEAN), torch.tensor(video.IMAGENET_STD)
    low, high = (-mean / std)[:, None, None, None], ((1 - mean) / std)[:, None, None, None]

    for clip, label in items_under_seed(dataset, 0):
        assert clip.shape == (3, num_frames, output_size, output_size)
        assert clip.dtype == torch.float32
        assert isinstance(label, int)
        assert 0 <= label < len(dataset.classes)
        assert (clip >= low - 1e-5).all()
        assert (clip <= high + 1e-5).all()


def test_fake_kinetics_reads_and_creates_no_files(tmp_path: pathlib.Path) -> None:
    missing = tmp_path / "missing"
    load(missing, "train", num_frames=4, frameskip=4, size=16, fake=True)
    assert not missing.exists()
    assert list(tmp_path.iterdir()) == []


def test_two_fake_kinetics_datasets_hold_identical_videos(tmp_path: pathlib.Path) -> None:
    first, second = (load(tmp_path, "train", num_frames=4, frameskip=4, size=16, fake=True) for _ in range(2))

    assert all(torch.equal(a, b) for a, b in zip(first.frames, second.frames, strict=True))
    assert torch.equal(first.labels, second.labels)
    for (first_clip, first_label), (second_clip, second_label) in zip(
        items_under_seed(first, 3), items_under_seed(second, 3), strict=True
    ):
        assert torch.equal(first_clip, second_clip)
        assert first_label == second_label


def test_the_splits_of_one_cache_share_its_videos_and_read_the_file_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frames = [torch.zeros(6, 16, 16, 3, dtype=torch.uint8) for _ in range(20)]
    labels = torch.arange(20) % 4
    names = [f"video_{index}" for index in range(20)]
    cache = {"frames": frames, "labels": labels, "names": names, "classes": list("abcd")}
    torch.save(cache, tmp_path / f"cache_16px_stride4_{video.CACHE_VERSION}.pt")
    reads = []
    read = torch.load

    def counted_read(*args: Any, **kwargs: Any) -> Any:
        reads.append(args)
        return read(*args, **kwargs)

    monkeypatch.setattr(torch, "load", counted_read)

    train, train_again, test = (load(tmp_path, split, 4, 4, 16) for split in ("train", "train", "test"))

    assert len(reads) == 1
    assert all(first is second for first, second in zip(train.frames, train_again.frames, strict=True))
    assert len(train) + len(test) == 20
