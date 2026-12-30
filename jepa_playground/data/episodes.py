"""Fixed-length windows over episodes of pixels and actions, held in memory or in a Lance dataset."""

import contextlib
import functools
import itertools
import multiprocessing
import os
import pathlib
import queue
import shlex
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, Protocol

import torch
from torch import Tensor
from torch.utils.data import Dataset, Subset
from torchvision import io

INDEX_COLUMNS = ("episode_idx", "step_idx")
NOTE = "note"  # the key of a dataset's note in its schema
IMAGE_ENCODERS: dict[str, Callable[[Tensor], Tensor]] = {"png": io.encode_png, "jpeg": io.encode_jpeg}
# Lance cannot be read in a forked loader worker, which is what Linux starts by default before Python 3.14.
WORKER_START_METHOD = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"


class EpisodeDataset(Protocol):
    """What a world model trains on: windows of consecutive steps, each inside one episode.

    A window is a dict with "pixels" (uint8 [T, H, W, C]) and "action" (float32 [T, frameskip * A]), plus any other
    column the data has, such as "state" or "proprio" ([T, ...]).

    Attributes:
        episodes: The id of every episode, [E], whether or not it is long enough to hold a window. It is the
            episode's "episode_idx" in a Lance dataset, and its place from 0 in memory.
        episode_ids: The id of the episode of each window, [N].
        action_mean: The mean of a window's action row over every step of the dataset, [frameskip * A].
        action_std: Its standard deviation, [frameskip * A].
    """

    episodes: Tensor
    episode_ids: Tensor
    action_mean: Tensor
    action_std: Tensor

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> dict[str, Tensor]: ...


class Episodes(Dataset):
    """Windows over episodes whose steps are stored end to end, one row per step, in columns that share their rows.

    A window's steps are frameskip rows apart, and it starts at every row that leaves its last step inside its
    episode. Each column keeps the row of each step except "action", which keeps every row, so a step carries the
    frameskip actions taken until the next one. An action the episode does not have is NaN: one stored so (the last
    of an episode in some files), and those the last step of a window would take from past the end of its episode.
    """

    def __init__(
        self,
        columns: Mapping[str, Any],
        lengths: Sequence[int] | Tensor,
        num_steps: int,
        frameskip: int = 1,
        keys: Sequence[str] | None = None,
    ) -> None:
        """Indexes the windows and measures the actions.

        Args:
            columns: Each column's rows, [sum(lengths), ...], in episode order. It must have "action", of [.., A].
            lengths: The number of steps of each episode, [E].
            num_steps: Steps per window, T.
            frameskip: Rows between two steps of a window.
            keys: The columns of a window. Every column when omitted.
        """

        self.columns = columns
        self.keys = list(keys or columns)
        self.num_steps = num_steps
        self.frameskip = frameskip
        lengths = torch.as_tensor(lengths, dtype=torch.long)
        windows = (lengths - (num_steps - 1) * frameskip).clamp(min=0)
        self.episodes = torch.arange(len(lengths))
        self.episode_ids = self.episodes.repeat_interleave(windows)
        within_episode = torch.arange(int(windows.sum())) - (windows.cumsum(0) - windows)[self.episode_ids]
        self._first_rows = (lengths.cumsum(0) - lengths)[self.episode_ids] + within_episode
        self._episode_ends = lengths.cumsum(0)[self.episode_ids]  # the row after the episode of each window

        actions = torch.as_tensor(self._columns()["action"][:], dtype=torch.float32)
        actions = actions[~actions.isnan().any(dim=1)]
        self.action_mean = actions.mean(dim=0).repeat(frameskip)
        self.action_std = actions.std(dim=0).repeat(frameskip)

    @classmethod
    def from_episodes(cls, episodes: Sequence[Mapping[str, Tensor]], num_steps: int, frameskip: int = 1) -> "Episodes":
        """Builds the dataset from one dict of columns per episode, each column [L, ...] for an episode of L steps."""

        columns = {key: torch.cat([episode[key] for episode in episodes]) for key in episodes[0]}
        return cls(columns, [len(episode["action"]) for episode in episodes], num_steps, frameskip)

    def _columns(self) -> Mapping[str, Any]:
        return self.columns

    def __len__(self) -> int:
        return len(self.episode_ids)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        first = int(self._first_rows[index])
        rows = self.num_steps * self.frameskip
        stop = min(first + rows, int(self._episode_ends[index]))
        columns = self._columns()
        # only "action" keeps the rows between two steps, so the other columns are asked for the steps alone.
        window = {
            key: torch.as_tensor(columns[key][first : stop : 1 if key == "action" else self.frameskip])
            for key in self.keys
        }
        if "action" in window:
            actions = window["action"].float()
            past_the_end = actions.new_full((first + rows - stop, actions.size(1)), torch.nan)
            window["action"] = torch.cat([actions, past_the_end]).reshape(self.num_steps, -1)
        return window


class LanceEpisodes(Episodes):
    """Windows over a Lance episode dataset with a row per step, read from disk one window at a time.

    "episode_idx" names the episode of each row, whose steps follow each other. A binary column holds an encoded image
    per row, read as uint8 [T, H, W, C]; the other columns hold a number or a fixed-size list of them per row.
    """

    def __init__(
        self, path: str | pathlib.Path, num_steps: int, frameskip: int = 1, keys: Sequence[str] | None = None
    ) -> None:
        """Reads the episode index and the actions; the other columns stay on disk.

        Args:
            path: The Lance dataset, a directory.
            num_steps: Steps per window, T.
            frameskip: Rows between two steps of a window.
            keys: The columns of a window. Every image and numeric column of the dataset when omitted.

        Raises:
            KeyError: if the dataset lacks one of keys or "action".
            ValueError: if the rows of an episode are not next to each other.
        """

        self.path = str(path)
        lance, arrow = _lance()
        self._dataset: Any = lance.dataset(self.path)
        readable = [field.name for field in self._dataset.schema if _is_readable(arrow, field.type)]
        columns = [key for key in readable if key not in INDEX_COLUMNS]
        if missing := [key for key in ["action", *(keys or columns)] if key not in columns]:
            raise KeyError(f"{self.path} has no column {missing} to read; it has {sorted(columns)}")
        episode_of_row = LanceColumn(self._dataset, "episode_idx")[:]
        episodes, lengths = episode_of_row.unique_consecutive(return_counts=True)
        if len(episodes) != len(episodes.unique()):
            raise ValueError(f"{self.path} is not grouped by episode: the rows of an episode must follow each other")
        super().__init__({}, lengths, num_steps, frameskip, keys or columns)
        # name the episodes as the file does, which leaves gaps where some were deleted.
        self.episodes = episodes.long()
        self.episode_ids = self.episodes[self.episode_ids]

    def _columns(self) -> Mapping[str, Any]:
        lance, _ = _lance()
        if self._dataset is None:
            self._dataset = lance.dataset(self.path)
        return {key: LanceColumn(self._dataset, key) for key in ("action", *self.keys)}

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_dataset": None}


class LanceColumn:
    """A column of a Lance dataset that reads a slice of its rows as a tensor, and no row the slice skips."""

    def __init__(self, dataset: Any, key: str) -> None:
        self.dataset = dataset
        self.key = key

    def __getitem__(self, rows: slice) -> Tensor:
        indices = range(*rows.indices(self.dataset.count_rows()))
        values = self.dataset.take(list(indices), columns=[self.key]).column(0).combine_chunks()
        _, arrow = _lance()
        if _is_image(arrow, values.type):
            encoded = (torch.frombuffer(bytearray(image), dtype=torch.uint8) for image in values.to_pylist())
            return torch.stack([io.decode_image(image) for image in encoded]).movedim(1, -1)
        if arrow.types.is_fixed_size_list(values.type):
            numbers = values.flatten().to_numpy(zero_copy_only=False)
            return torch.tensor(numbers).reshape(len(values), values.type.list_size)
        return torch.tensor(values.to_numpy(zero_copy_only=False))


def open_lance(path: str | pathlib.Path) -> Any:
    """Returns the Lance dataset at path, or None if there is none yet."""

    lance, _ = _lance()
    # a first write that was cut short leaves the directory without a version of the dataset in it.
    return lance.dataset(str(path)) if (pathlib.Path(path) / "_versions").exists() else None


def note_of(dataset: Any) -> str | None:
    """Returns the note the Lance dataset was created with, or None if it has none."""

    found = (dataset.schema.metadata or {}).get(NOTE.encode())
    return None if found is None else found.decode()


def append_episodes(
    path: str | pathlib.Path,
    episodes: Iterable[Mapping[str, Tensor]],
    image_format: Literal["png", "jpeg"] = "png",
    note: str | None = None,
) -> None:
    """Adds episodes after those of the Lance dataset at path, which is created if missing.

    They are read one at a time, so a generator can give more than memory holds, and on the thread that calls this, so
    one that draws frames keeps to the thread its renderer belongs to. They are added all together or, on an error,
    not at all. Only one process may write to a dataset at a time.

    Args:
        path: The Lance dataset, a directory ending in .lance.
        episodes: One dict of columns per episode of L steps: images (uint8 [L, H, W, C], C 1 or 3), vectors
            ([L, D]) or numbers ([L]).
        image_format: How images are encoded. "png" keeps every pixel as it is, "jpeg" is smaller.
        note: Kept with a dataset that is created here, and given back by `note_of`.

    Raises:
        ValueError: if a column has another shape or length, or the episodes and the dataset differ in their columns.
    """

    remaining = iter(episodes)
    first = next(remaining, None)
    if first is None:
        return
    lance, arrow = _lance()
    dataset = open_lance(path)
    if dataset is None:
        types, first_episode = _arrow_types(arrow, first), 0
    else:
        types = {field.name: field.type for field in dataset.schema}
        first_episode = int(LanceColumn(dataset, "episode_idx")[:].max()) + 1
    schema = arrow.schema(list(types.items()), metadata=None if note is None else {NOTE: note})

    def batches(pool: ThreadPoolExecutor) -> Iterator[Any]:
        for index, episode in enumerate(itertools.chain([first], remaining), first_episode):
            lengths = {key: len(column) for key, column in episode.items()}
            length = lengths["action"]
            if any(other != length for other in lengths.values()):
                raise ValueError(f"the columns of an episode must each have a row per step, not {lengths}")
            if (found := _arrow_types(arrow, episode)) != types:
                raise ValueError(f"cannot add an episode of {_named(found)} to {path}, which holds {_named(types)}")
            columns = {**episode, "episode_idx": torch.full((length,), index), "step_idx": torch.arange(length)}
            arrays = [_arrow_array(arrow, columns[key], kind, encode, pool) for key, kind in types.items()]
            yield arrow.record_batch(arrays, schema=schema)

    def encode(image: Tensor) -> bytes:
        encoded: bytes = IMAGE_ENCODERS[image_format](image).numpy().tobytes()
        return encoded

    # Lance writes from a thread of its own and takes what this one hands it: a batch, an error or None at the end.
    handed: queue.Queue[Any] = queue.Queue(maxsize=2)

    def taken() -> Iterator[Any]:
        while (item := handed.get()) is not None:
            if isinstance(item, BaseException):
                raise item
            yield item

    def hand(item: Any) -> None:
        # a writer that has failed takes nothing more.
        while not writing.done():
            with contextlib.suppress(queue.Full):
                handed.put(item, timeout=0.1)
                return

    # the encoders release Python's lock, so threads encode several images at once.
    with ThreadPoolExecutor() as pool:
        reader = arrow.RecordBatchReader.from_batches(schema, taken())
        mode = "create" if dataset is None else "append"
        writing = pool.submit(lance.write_dataset, reader, str(path), mode=mode)
        error: BaseException | None = None
        try:
            for batch in batches(pool):
                hand(batch)
                if writing.done():
                    break
        except BaseException as raised:
            error = raised
        hand(error)
        try:
            writing.result()
        except Exception:
            # Lance reports an error of the episodes as text in an error of its own.
            if error is not None:
                raise error from None
            raise


@functools.cache
def _lance_process() -> int:
    """Returns the process that first used Lance; a forked child inherits the answer, a spawned one does not."""

    return os.getpid()


def _lance() -> tuple[Any, Any]:
    """Returns the lance and pyarrow modules."""

    try:
        import lance
        import pyarrow
    except ImportError as error:
        raise ImportError('Lance episode files need the data extra: pip install "jepa-playground[data]"') from error
    # Lance's threads do not survive a fork, so a read in the child of a process that used it can crash or hang.
    if _lance_process() != os.getpid():
        raise RuntimeError(
            "Lance cannot be used in a forked process: give the DataLoader "
            f'multiprocessing_context="{WORKER_START_METHOD}"'
        )
    return lance, pyarrow


def _is_image(arrow: Any, kind: Any) -> bool:
    return arrow.types.is_binary(kind) or arrow.types.is_large_binary(kind)


def _is_readable(arrow: Any, kind: Any) -> bool:
    number = kind.value_type if arrow.types.is_fixed_size_list(kind) else kind
    is_number = arrow.types.is_integer(number) or arrow.types.is_floating(number) or arrow.types.is_boolean(number)
    return is_number or _is_image(arrow, kind)


def _arrow_types(arrow: Any, episode: Mapping[str, Tensor]) -> dict[str, Any]:
    """Returns the Arrow type of each column that episode is stored as, the index columns first."""

    types = dict.fromkeys(INDEX_COLUMNS, arrow.int32())
    for key, column in episode.items():
        number = arrow.from_numpy_dtype(column[:0].numpy().dtype)
        if column.dtype == torch.uint8 and column.ndim == 4 and column.shape[-1] in (1, 3):
            types[key] = arrow.binary()
        elif column.ndim == 2:
            types[key] = arrow.list_(number, column.shape[1])
        elif column.ndim == 1:
            types[key] = number
        else:
            raise ValueError(f"cannot store column {key!r} of {column.dtype} and shape {list(column.shape)}")
    return types


def _arrow_array(
    arrow: Any, column: Tensor, kind: Any, encode: Callable[[Tensor], bytes], pool: ThreadPoolExecutor
) -> Any:
    if _is_image(arrow, kind):
        return arrow.array(list(pool.map(encode, column.movedim(-1, 1))), type=kind)
    if arrow.types.is_fixed_size_list(kind):
        return arrow.FixedSizeListArray.from_arrays(arrow.array(column.flatten().numpy()), type=kind)
    return arrow.array(column.numpy(), type=kind)


def _named(types: Mapping[str, Any]) -> str:
    return ", ".join(f"{key} ({kind})" for key, kind in types.items() if key not in INDEX_COLUMNS)


def check_format(path: str | pathlib.Path) -> None:
    """Raises ValueError, in one line that says what to do, unless path ends as a Lance dataset does."""

    path = pathlib.Path(path)
    if path.suffix in (".h5", ".hdf5"):
        command = shlex.join(["jepa-playground", "convert", str(path), str(path.with_suffix(".lance"))])
        raise ValueError(f"{path} is an HDF5 file: convert it first with `{command}`")
    if path.suffix != ".lance":
        raise ValueError(f"cannot read {path}: an episode dataset is a Lance dataset, whose name ends in .lance")


def load_episodes(
    path: str | pathlib.Path, num_steps: int, frameskip: int = 1, keys: Sequence[str] | None = None
) -> LanceEpisodes:
    """Opens the Lance episode dataset at path.

    Args:
        path: The dataset, a directory ending in .lance.
        num_steps: Steps per window, T.
        frameskip: Rows between two steps of a window.
        keys: The columns of a window. Every image and numeric column of the dataset when omitted.

    Returns:
        The windows of the dataset.

    Raises:
        FileNotFoundError: if there is nothing at path.
        ValueError: if path does not end in .lance. For an HDF5 file it names the command that converts it.
    """

    check_format(path)
    if not pathlib.Path(path).exists():
        raise FileNotFoundError(f"there is no episode dataset at {path}")
    return LanceEpisodes(path, num_steps, frameskip, keys)


class EpisodeSubset(Subset):
    """The windows of some episodes of an episode dataset, with the action statistics of the whole of it."""

    def __init__(self, dataset: EpisodeDataset, episodes: Tensor) -> None:
        """episodes [E'] names the episodes of dataset to keep."""

        keep = torch.isin(dataset.episode_ids, episodes)
        super().__init__(dataset, keep.nonzero().flatten().tolist())  # type: ignore[arg-type]
        self.episodes = episodes
        self.episode_ids = dataset.episode_ids[keep]
        self.action_mean, self.action_std = dataset.action_mean, dataset.action_std


def split_episodes(dataset: EpisodeDataset, test_fraction: float, seed: int = 0) -> tuple[EpisodeSubset, EpisodeSubset]:
    """Splits the windows into train and test by episode, so no episode has windows on both sides.

    The episodes are parted before their windows are counted, so a dataset read again with another window length
    holds the same episodes out. One with more episodes is split another way, so this is for a probe that is fitted and
    scored at once, and not for what a run trains on.

    Args:
        dataset: The windows to split.
        test_fraction: The share of episodes (not windows) to hold out, rounded to a whole number of episodes. 0
            holds none out.
        seed: Fixes which episodes are held out.

    Returns:
        The train windows and the test windows.

    Raises:
        ValueError: if test_fraction rounds to every episode, or is not 0 and rounds to none.
    """

    episodes = dataset.episodes
    order = episodes[torch.randperm(len(episodes), generator=torch.Generator().manual_seed(seed))]
    held_out = round(len(episodes) * test_fraction)
    if held_out == len(episodes) or (test_fraction and not held_out):
        raise ValueError(f"test_fraction {test_fraction} of {len(episodes)} episodes holds {held_out} out of training.")
    return EpisodeSubset(dataset, order[held_out:]), EpisodeSubset(dataset, order[:held_out])
