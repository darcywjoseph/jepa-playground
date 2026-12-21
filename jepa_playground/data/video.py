"""Video-based utility functions."""

import csv
import functools
import logging
import multiprocessing
import os
import pathlib
import shutil
import tarfile
import tempfile
from collections.abc import Sequence
from typing import Any

import av
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision.transforms import v2

from jepa_playground.data import IMAGENET_MEAN, IMAGENET_STD, SPLITS, Labelled

logger = logging.getLogger(__name__)

CACHE_VERSION = "all"  # change it when the cache's contents change, so an old cache is rebuilt, not read


def decode_video(path: str, frame_stride: int, size: int) -> torch.Tensor | None:
    """Decode every frame_stride-th frame + resize & crop to size.

    Args:
        path: path to a video file.
        frame_stride: which n-th frames to keep.
        size: output height and width in pixels.

    Returns:
        frames of shape [F, size, size, 3] in uint8.
    """

    try:
        with av.open(path) as container:
            stream = container.streams.video[0]
            frames = []

            for i, frame in enumerate(container.decode(stream)):
                if i % frame_stride:
                    continue

                # resize the short side to `size`, then crop the centre square.
                scale = size / min(frame.width, frame.height)
                width, height = round(frame.width * scale), round(frame.height * scale)
                image = frame.reformat(width=width, height=height, format="rgb24").to_ndarray()
                top, left = (height - size) // 2, (width - size) // 2

                frames.append(image[top : top + size, left : left + size])

    except (av.FFmpegError, IndexError):
        return None

    if not frames:
        return None

    return torch.from_numpy(np.stack(frames))


def _decode_job(job: tuple[str, int, int]) -> torch.Tensor | None:
    """Unpacks a (path, frame_stride, size) for decoding."""
    return decode_video(*job)


def build_kinetics_cache(data_dir: str, frame_stride: int, size: int) -> pathlib.Path:
    """Extract Kinetics-400 parts and decode every video into a cache.

    Expects data_dir/train.csv and data_dir/targz/*.tar.gz (from the CVDF mirror).
    Skips a part that is already extracted. Skips the decoding if the cache exists and no part was extracted.

    The cache keeps every video however short, so clips of any length share it and hold out the same videos.

    Args:
        data_dir: folder with Kinetics-400.
        frame_stride: which n-th frames to keep.
        size: frame height and width in pixels.

    Returns:
        Path of the cache file.
    Raises:
        FileNotFoundError: if there are no videos to extract or decode, so no empty cache is kept.
    """

    root = pathlib.Path(data_dir)
    cache = root / f"cache_{size}px_stride{frame_stride}_{CACHE_VERSION}.pt"
    video_dir = root / "videos"

    # extract each part into its own folder, so a part downloaded later is seen as not yet extracted.
    for part in sorted((root / "targz").glob("*.tar.gz")):
        extracted = video_dir / part.name.removesuffix(".tar.gz")
        if extracted.exists():
            continue
        logger.info(f"extracting {part.name}")
        cache.unlink(missing_ok=True)  # it lacks this part's videos.
        # a folder of this run's own, so two runs started together do not extract into the same one.
        partial = pathlib.Path(tempfile.mkdtemp(dir=root, prefix="videos.partial."))
        try:
            with tarfile.open(part) as tar:
                tar.extractall(partial, filter="data")
            video_dir.mkdir(exist_ok=True)
            if not extracted.exists():
                partial.rename(extracted)
        finally:
            shutil.rmtree(partial, ignore_errors=True)

    if cache.exists():
        return cache
    if not video_dir.exists():
        raise FileNotFoundError(f"{root / 'targz'} holds no Kinetics-400 .tar.gz parts. Download them there first.")

    # video files are named <youtube_id>_<start:06d>_<end:06d>.mp4
    labels = {}
    with open(root / "train.csv") as file:
        for row in csv.DictReader(file):
            key = f"{row['youtube_id']}_{int(row['time_start']):06d}_{int(row['time_end']):06d}"
            labels[key] = row["label"]

    classes = sorted(set(labels.values()))

    # by name, as videos extracted by an older version sit beside the parts' folders.
    paths = sorted({p.stem: p for p in video_dir.rglob("*.mp4") if p.stem in labels}.values())
    logger.info(f"decoding {len(paths)} videos")

    with multiprocessing.Pool() as pool:
        decoded = pool.map(_decode_job, [(str(p), frame_stride, size) for p in paths], chunksize=8)

    kept = [
        (frames, classes.index(labels[p.stem])) for p, frames in zip(paths, decoded, strict=True) if frames is not None
    ]

    logger.info(f"kept {len(kept)} of {len(paths)} videos")
    if not kept:
        raise FileNotFoundError(f"{video_dir} holds no video that decodes and that train.csv names.")

    # named by process, so two runs started together do not write the same file.
    partial = cache.with_suffix(f".pt.partial{os.getpid()}")
    try:
        torch.save(
            {
                "frames": [frames for frames, _ in kept],
                "labels": torch.tensor([label for _, label in kept]),
                "classes": classes,
            },
            partial,
        )
        os.replace(partial, cache)
    finally:
        partial.unlink(missing_ok=True)

    return cache


def held_out(labels: torch.Tensor, test_fraction: float | None) -> torch.Tensor:
    """Returns a bool mask [N] that holds out test_fraction (floor or ceiling) of each class, fixed by labels alone.

    Returns:
        True for a held-out video. A class never holds out its last video, so every test class is also trained on.
    """

    # shuffle with a fixed seed, sort by class, then hold out every (1 / test_fraction)-th video of that order.
    order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(0))
    order = order[labels[order].argsort(stable=True)]
    position = torch.arange(len(labels) + 1, dtype=torch.float64) * (test_fraction or 0)
    test = torch.zeros(len(labels), dtype=torch.bool)
    test[order] = position[1:].floor() > position[:-1].floor()
    first = torch.zeros(len(labels), dtype=torch.bool)
    first[order] = labels[order].diff(prepend=torch.tensor([-1])) != 0
    trained = torch.bincount(labels[~test], minlength=len(torch.bincount(labels)))
    return test & ~(first & (trained[labels] == 0))


@functools.lru_cache(maxsize=2)
def _read_cache(cache: pathlib.Path) -> dict[str, Any]:
    """Reads a video cache once per process, so every split and every kNN check shares its videos in memory."""

    return torch.load(cache)


class VideoClips(Dataset):
    """num_frames long clips from the videos of one split of a video cache.

    With random_start, each __getitem__ gets a random start frame meaning every epoch sees different clips.
    Without, it gets the centre clip, so evaluation sees the same clip every time.

    Augmentations are applied with the same random parameters to every frame of a clip.
    """

    def __init__(
        self,
        cache: pathlib.Path,
        num_frames: int,
        split: str,
        test_fraction: float | None,
        augmentations: Sequence[nn.Module] = (),
        random_start: bool = False,
    ) -> None:

        data = _read_cache(cache)
        test = held_out(data["labels"], test_fraction).tolist()
        # skip videos too short for one clip, and those of the other split
        keep = [
            i for i, frames in enumerate(data["frames"]) if len(frames) >= num_frames and test[i] == (split == "test")
        ]
        self.frames: list[torch.Tensor] = [data["frames"][i] for i in keep]
        self.labels: torch.Tensor = data["labels"][keep]
        self.classes: list[str] = data["classes"]
        self.num_frames = num_frames
        self.random_start = random_start
        self.transform = v2.Compose(
            [
                *augmentations,
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Returns (video [C, T, H, W], label) for one clip of video `index`."""

        frames = self.frames[index]
        last = len(frames) - self.num_frames
        start = torch.randint(0, last + 1, (1,)).item() if self.random_start else last // 2
        clip = frames[start : start + self.num_frames].permute(0, 3, 1, 2)  # [T, C, H, W]

        clip = self.transform(clip)

        return clip.permute(1, 0, 2, 3), int(self.labels[index])  # [C, T, H, W]


class FakeVideoClips(VideoClips):
    """VideoClips over random videos held in memory, for tests. Reads no files.

    Each video is uint8 [num_frames + 4, size, size, 3], the layout of a decoded cache video, so clips
    are cut, augmented and normalised exactly as in VideoClips. The videos are the same for the same seed.
    The split is held out from num_videos videos as from a cache.
    """

    def __init__(
        self,
        num_frames: int,
        size: int,
        split: str,
        test_fraction: float | None,
        augmentations: Sequence[nn.Module] = (),
        random_start: bool = False,
        num_videos: int = 20,
        num_classes: int = 4,
        seed: int = 0,
    ) -> None:

        generator = torch.Generator().manual_seed(seed)
        frames = [
            torch.randint(0, 256, (num_frames + 4, size, size, 3), dtype=torch.uint8, generator=generator)
            for _ in range(num_videos)
        ]
        labels = torch.randint(0, num_classes, (num_videos,), generator=generator)
        keep = held_out(labels, test_fraction) == (split == "test")
        self.frames = [video for video, kept in zip(frames, keep, strict=True) if kept]
        self.labels = labels[keep]
        self.classes = [f"fake_{i}" for i in range(num_classes)]
        self.num_frames = num_frames
        self.random_start = random_start
        self.transform = v2.Compose(
            [
                *augmentations,
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )


# name -> function that decodes the dataset into a cache of videos, if not already done, and returns its path
VIDEO_DATASETS = {"kinetics400": build_kinetics_cache}


def check_dataset(name: str) -> None:
    """Raises ValueError, in one line, unless name is in VIDEO_DATASETS."""

    if name not in VIDEO_DATASETS:
        raise ValueError(f"data.dataset is {name!r}; use one of: {', '.join(VIDEO_DATASETS)}.")


def load_videos(
    name: str,
    data_dir: str,
    split: str,
    num_frames: int,
    frame_stride: int,
    size: int,
    test_fraction: float | None,
    augmentations: Sequence[nn.Module] = (),
    random_start: bool = False,
    fake: bool = False,
) -> Labelled:
    """Returns clips of split of the video dataset name, building its cache in data_dir if it is not there.

    Args:
        name: a key of VIDEO_DATASETS, e.g. "kinetics400".
        split: "test" is test_fraction of each class's videos, the same in every run; "train" is the rest.
        num_frames: frames per clip; shorter videos are skipped.
        test_fraction: 0 or None holds nothing out, so there is no test split.
        augmentations: random transforms applied alike to every frame of a clip.
        random_start: each clip starts at a random frame of its video, as in training; otherwise at the centre.
        fake: 20 random videos of 4 classes instead, read from nowhere.

    Raises:
        ValueError: if name or split is unknown, test_fraction is outside [0, 1), or the test split holds nothing.
    """

    check_dataset(name)
    if split not in SPLITS:
        raise ValueError(f"split is {split!r}; use one of: {', '.join(SPLITS)}.")
    if not 0 <= (test_fraction or 0) < 1:
        raise ValueError(f"data.test_fraction is {test_fraction}; use a fraction from 0 up to, but not including, 1.")
    if split == "test" and not test_fraction:
        raise ValueError("data.test_fraction is 0, so the run trained on every video and holds none out to test on.")

    if fake:
        dataset: VideoClips = FakeVideoClips(num_frames, size, split, test_fraction, augmentations, random_start)
    else:
        cache = VIDEO_DATASETS[name](data_dir, frame_stride, size)
        dataset = VideoClips(cache, num_frames, split, test_fraction, augmentations, random_start)
    return Labelled(dataset, len(dataset.classes))
