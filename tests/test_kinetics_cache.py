"""The Kinetics-400 cache, built from archives of tiny videos packed as the CVDF mirror packs them."""

import csv
import os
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


def test_a_build_keeps_no_file_open_for_each_video(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    open_files = []
    save = torch.save

    def counted(state: object, file: str | pathlib.Path) -> None:
        open_files.append(len(os.listdir("/dev/fd")))
        save(state, file)

    monkeypatch.setattr(torch, "save", counted)
    for num_videos in (30, 1):
        write_kinetics(tmp_path / str(num_videos), [[("a", 10)] * num_videos])
        video.build_kinetics_cache(str(tmp_path / str(num_videos)), 1, SIZE)

    # allows for a few files that have nothing to do with the videos.
    assert open_files[0] - open_files[1] < 15


def test_an_extraction_that_stopped_part_way_starts_again(tmp_path: pathlib.Path) -> None:
    write_kinetics(tmp_path, [[("a", 10)], [("b", 20)]])
    second = tmp_path / "targz" / "part_1.tar.gz"
    whole = second.read_bytes()
    second.write_bytes(b"a download still running")

    with pytest.raises(tarfile.ReadError):
        shades(tmp_path, "train", 8)
    second.write_bytes(whole)

    assert shades(tmp_path, "train", 8) == {0, 8}


def test_a_data_dir_without_archives_is_refused_and_extracts_them_once_they_are_there(tmp_path: pathlib.Path) -> None:
    (tmp_path / "targz").mkdir()
    with pytest.raises(FileNotFoundError, match="holds no Kinetics-400 .tar.gz parts"):
        shades(tmp_path, "train", 8)
    write_kinetics(tmp_path, [[("a", 10)], [("b", 20)]])

    assert shades(tmp_path, "train", 8) == {0, 8}


def test_a_part_downloaded_after_the_first_build_is_extracted_and_decoded(tmp_path: pathlib.Path) -> None:
    write_kinetics(tmp_path, [[("a", 10)]])
    assert shades(tmp_path, "train", 8) == {0}
    write_kinetics(tmp_path, [[("a", 10)], [("b", 20)]])
    video._read_cache.cache_clear()  # as a new process would start.

    assert shades(tmp_path, "train", 8) == {0, 8}


def test_a_part_downloaded_later_reaches_the_cache_of_every_frameskip(tmp_path: pathlib.Path) -> None:
    def videos(frameskip: int) -> int:
        video._read_cache.cache_clear()  # as a new process would start.
        return len(video._read_cache(video.build_kinetics_cache(str(tmp_path), frameskip, SIZE))["frames"])

    write_kinetics(tmp_path, [[("a", 10)]])
    assert (videos(1), videos(2)) == (1, 1)
    write_kinetics(tmp_path, [[("a", 10)], [("b", 20)]])

    assert (videos(1), videos(2)) == (2, 2)


def test_a_part_downloaded_later_moves_no_video_from_the_training_split_to_the_test_split(
    tmp_path: pathlib.Path,
) -> None:
    first = [(label, 10) for label in ("a", "b") for _ in range(6)]
    write_kinetics(tmp_path, [first])
    train, test = (shades(tmp_path, split, 8, 0.5) for split in ("train", "test"))
    write_kinetics(tmp_path, [first, first])
    video._read_cache.cache_clear()  # as a new process would start.

    assert test and train
    assert shades(tmp_path, "test", 8, 0.5) > test
    assert not shades(tmp_path, "test", 8, 0.5) & train


def test_videos_extracted_before_the_archives_were_removed_still_build_a_cache(tmp_path: pathlib.Path) -> None:
    write_kinetics(tmp_path, [[("a", 10)], [("b", 20)]])
    assert shades(tmp_path, "train", 8) == {0, 8}
    for file in (*tmp_path.glob("targz/*"), *tmp_path.glob("cache_*.pt")):
        file.unlink()

    assert shades(tmp_path, "train", 8) == {0, 8}


def test_videos_that_train_csv_does_not_name_leave_no_cache(tmp_path: pathlib.Path) -> None:
    write_kinetics(tmp_path, [[("a", 10)]])
    (tmp_path / "train.csv").write_text("label,youtube_id,time_start,time_end,split\n")

    with pytest.raises(FileNotFoundError, match="holds no video"):
        shades(tmp_path, "train", 8)
    assert not list(tmp_path.glob("cache_*.pt"))
