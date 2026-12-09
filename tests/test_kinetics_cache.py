"""The Kinetics-400 cache, built from archives of tiny videos packed as the CVDF mirror packs them."""

import csv
import pathlib
import tarfile

import av
import numpy as np
import pytest
import torch

from jepa_playground.data import video

SIZE = 16


def write_video(path: pathlib.Path, num_frames: int, shade: int) -> None:
    """Writes a video of num_frames frames of one grey, so the video can be told by its shade."""

    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=8)
        stream.width = stream.height = SIZE  # type: ignore[attr-defined]
        stream.pix_fmt = "yuv420p"  # type: ignore[attr-defined]
        frame = av.VideoFrame.from_ndarray(np.full((SIZE, SIZE, 3), shade, np.uint8), format="rgb24")
        for _ in range(num_frames):
            container.mux(stream.encode(frame))  # type: ignore[attr-defined]
        container.mux(stream.encode())  # type: ignore[attr-defined]


def write_kinetics(root: pathlib.Path, parts: list[list[tuple[str, int]]]) -> None:
    """Writes root/train.csv and one archive in root/targz per part of (class, number of frames) videos.

    The n-th video is all of shade 8 * n.
    """

    (root / "targz").mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str | int]] = []
    for number, part in enumerate(parts):
        with tarfile.open(root / "targz" / f"part_{number}.tar.gz", "w:gz") as archive:
            for label, num_frames in part:
                start = len(rows)
                rows.append({"label": label, "youtube_id": label, "time_start": start, "time_end": start + 10})
                name = root / f"{label}_{start:06d}_{start + 10:06d}.mp4"
                write_video(name, num_frames, 8 * start)
                archive.add(name, arcname=f"part_{number}/{name.name}")
                name.unlink()
    with open(root / "train.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def shades(root: pathlib.Path, split: str, num_frames: int, test_fraction: float | None = None) -> set[int]:
    """Returns the videos of split, each by its shade."""

    clips = video.load_videos("kinetics400", str(root), split, num_frames, 1, SIZE, test_fraction).dataset
    return {round(int(frames[0, 0, 0, 0]) / 8) * 8 for frames in clips.frames}  # type: ignore[attr-defined]


def test_a_cache_built_for_long_clips_still_serves_the_shorter_videos_to_short_clips(tmp_path: pathlib.Path) -> None:
    write_kinetics(tmp_path, [[("short", 10), ("long", 20)]])

    assert shades(tmp_path, "train", 16) == {8}
    assert shades(tmp_path, "train", 8) == {0, 8}


def test_clips_of_any_length_hold_out_the_same_videos(tmp_path: pathlib.Path) -> None:
    # as V-JEPA 2's phases, which cut longer clips from the same videos in the cooldown.
    write_kinetics(tmp_path, [[(label, length) for label in ("a", "b") for length in (10, 20, 10, 20)]])

    long_train, long_test = (shades(tmp_path, split, 16, 0.5) for split in ("train", "test"))
    short_train, short_test = (shades(tmp_path, split, 8, 0.5) for split in ("train", "test"))

    assert long_test and long_train
    assert not long_test & short_train and not short_test & long_train


def test_a_cache_left_half_written_is_built_again(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_kinetics(tmp_path, [[("a", 10), ("b", 20)]])
    save = torch.save

    def interrupted(state: object, file: str | pathlib.Path) -> None:
        pathlib.Path(file).write_bytes(b"half a cache")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", interrupted)
    with pytest.raises(KeyboardInterrupt):
        shades(tmp_path, "train", 8)
    monkeypatch.setattr(torch, "save", save)

    assert shades(tmp_path, "train", 8) == {0, 8}


def test_an_extraction_that_stopped_part_way_starts_again(tmp_path: pathlib.Path) -> None:
    write_kinetics(tmp_path, [[("a", 10)], [("b", 20)]])
    second = tmp_path / "targz" / "part_1.tar.gz"
    whole = second.read_bytes()
    second.write_bytes(b"a download still running")

    with pytest.raises(tarfile.ReadError):
        shades(tmp_path, "train", 8)
    second.write_bytes(whole)

    assert shades(tmp_path, "train", 8) == {0, 8}
