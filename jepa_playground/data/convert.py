"""Turns an HDF5 episode file in the stable-worldmodel layout into a Lance episode dataset.

Usage: jepa-playground convert data/pusht_expert_train.h5 data/pusht_expert_train.lance
"""

import argparse
import datetime
import pathlib
import time
from collections.abc import Generator
from typing import Any, Literal

import numpy as np
import torch

from jepa_playground.data.episodes import IMAGE_ENCODERS, INDEX_COLUMNS, LanceColumn, append_episodes, open_lance

HDF5_INDEX = ("ep_len", "ep_offset")
# a stopped conversion loses at most this many episodes, seconds of work.
EPISODES_PER_COMMIT = 200


def convert(
    source: pathlib.Path, destination: pathlib.Path, image_format: Literal["png", "jpeg"] = "png"
) -> Generator[tuple[int, int], None, None]:
    """Adds the episodes of source that destination does not hold yet, a few hundred per commit.

    The work is done as the result is iterated. Stopping early leaves what was committed, and a later call continues
    from there.

    Args:
        source: An HDF5 file with "ep_len" and "ep_offset" ([E]) and one dataset per column with a row per step.
        destination: The Lance dataset, created if missing. It gets every numeric column of source.
        image_format: How images are encoded. "png" keeps every pixel as it is, "jpeg" is smaller.

    Yields:
        (episodes destination holds, episodes in source), once before the first commit and after each one.

    Raises:
        ValueError: if source cannot be read as such a file, or destination holds anything but its first episodes.
    """

    if not source.is_file():
        raise ValueError(f"{source} is not a file: give an HDF5 episode file")
    h5py = _h5py()
    try:
        file = h5py.File(source, "r")
    except OSError as error:
        raise ValueError(f"cannot read {source} as an HDF5 file: {error}") from error
    with file:
        columns = {
            key: item for key, item in file.items() if isinstance(item, h5py.Dataset) and item.dtype.kind in "biuf"
        }
        if missing := [key for key in (*HDF5_INDEX, "action") if key not in columns]:
            raise ValueError(f"{source} is not in the stable-worldmodel layout: it has no numeric dataset {missing}")
        lengths, offsets = (columns.pop(key)[:] for key in HDF5_INDEX)
        episodes = [slice(start, start + length) for start, length in zip(offsets, lengths, strict=True)]
        for key in INDEX_COLUMNS:
            columns.pop(key, None)

        done = _count_converted(destination, columns["action"][:], episodes)
        if done is None:
            raise ValueError(f"{destination} does not hold the first episodes of {source}: give another destination")
        yield done, len(episodes)
        while done < len(episodes):
            chunk = episodes[done : done + EPISODES_PER_COMMIT]
            made = ({key: torch.from_numpy(column[rows]) for key, column in columns.items()} for rows in chunk)
            append_episodes(destination, made, image_format)
            done += len(chunk)
            yield done, len(episodes)


def _count_converted(destination: pathlib.Path, actions: np.ndarray, episodes: list[slice]) -> int | None:
    """Returns how many episodes destination holds, or None if they are not the first ones of the source.

    They are when they have the lengths and the actions of the source's.
    """

    dataset = open_lance(destination)
    if dataset is None:
        return 0
    if missing := {"episode_idx", "action"} - set(dataset.schema.names):
        raise ValueError(f"{destination} is not an episode dataset: it has no column {sorted(missing)}")
    held = np.bincount(LanceColumn(dataset, "episode_idx")[:].numpy())
    first = episodes[: len(held)]
    if not np.array_equal(held, [rows.stop - rows.start for rows in first]):
        return None
    expected = np.concatenate([actions[rows] for rows in first])
    return len(held) if np.array_equal(LanceColumn(dataset, "action")[:], expected, equal_nan=True) else None


def _h5py() -> Any:
    try:
        import h5py
        import hdf5plugin  # noqa: F401  registers the codecs published episode files are compressed with
    except ImportError as error:
        raise ImportError('HDF5 episode files need the data extra: pip install "jepa-playground[data]"') from error
    return h5py


def main() -> None:
    """Converts the file named on the command line, and prints how far it is after each commit."""

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=pathlib.Path, help="the HDF5 episode file")
    parser.add_argument(
        "destination",
        type=pathlib.Path,
        help="the Lance dataset to write, ending in .lance; run a stopped conversion again to continue it",
    )
    parser.add_argument(
        "--image-format",
        choices=IMAGE_ENCODERS,
        default="png",
        help="png keeps every pixel as it is, jpeg is smaller (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.destination.suffix != ".lance":
        parser.error(f"{args.destination} does not end in .lance")

    try:
        progress = convert(args.source, args.destination, args.image_format)
        held, total = next(progress)
        if held == total:
            print(f"{args.destination} already holds all {total} episodes of {args.source}")
            return
        print(f"converting episodes {held + 1} to {total} of {args.source}", flush=True)
        start = time.monotonic()
        for done, _ in progress:
            rate = (done - held) / (time.monotonic() - start)
            left = datetime.timedelta(seconds=round((total - done) / rate))
            print(f"{done} of {total} episodes, {rate:.1f} per second, {left} left", flush=True)
    except (ImportError, ValueError) as error:
        parser.error(str(error))
    print(f"saved {args.destination}")


if __name__ == "__main__":
    main()
