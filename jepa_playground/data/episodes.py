"""Fixed-length windows over episodes of pixels and actions, held in memory or in an HDF5 file."""

import pathlib
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import torch
from torch import Tensor
from torch.utils.data import Dataset, Subset

HDF5_SUFFIXES = (".h5", ".hdf5")
HDF5_INDEX = ("ep_len", "ep_offset")


class EpisodeDataset(Protocol):
    """What a world model trains on: windows of consecutive steps, each inside one episode.

    A window is a dict with "pixels" (uint8 [T, H, W, C]) and "action" (float32 [T, frameskip * A]), plus any other
    column the data has, such as "state" or "proprio" ([T, ...]).

    Attributes:
        episodes: Every episode of the dataset, [E], whether or not it is long enough to hold a window.
        episode_ids: The episode of each window, [N].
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

    A window covers num_steps * frameskip rows and starts at every row that leaves it inside its episode. Each column
    keeps every frameskip-th row except "action", which keeps them all, so a step carries the frameskip actions taken
    until the next one. A step with no action (the last of an episode in some files) is stored as NaN and returned so.
    """

    def __init__(
        self,
        columns: Mapping[str, Any],
        lengths: Sequence[int] | Tensor,
        num_steps: int,
        frameskip: int = 1,
        offsets: Sequence[int] | Tensor | None = None,
    ) -> None:
        """Indexes the windows and measures the actions.

        Args:
            columns: Each column's rows, [sum(lengths), ...]. "action" ([sum(lengths), A]) is required.
            lengths: The number of steps of each episode, [E].
            num_steps: Steps per window, T.
            frameskip: Rows between two steps of a window.
            offsets: The first row of each episode, [E]. Episodes follow each other without a gap when omitted.
        """

        self.columns = columns
        self.num_steps = num_steps
        self.frameskip = frameskip
        lengths = torch.as_tensor(lengths, dtype=torch.long)
        offsets = lengths.cumsum(0) - lengths if offsets is None else torch.as_tensor(offsets, dtype=torch.long)
        windows = (lengths - num_steps * frameskip + 1).clamp(min=0)
        self.episodes = torch.arange(len(lengths))
        self.episode_ids = self.episodes.repeat_interleave(windows)
        within_episode = torch.arange(int(windows.sum())) - (windows.cumsum(0) - windows)[self.episode_ids]
        self._first_rows = offsets[self.episode_ids] + within_episode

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
        rows = slice(first, first + self.num_steps * self.frameskip)
        window = {key: torch.as_tensor(column[rows]) for key, column in self._columns().items()}
        return {
            key: data.float().reshape(self.num_steps, -1) if key == "action" else data[:: self.frameskip]
            for key, data in window.items()
        }


class HDF5Episodes(Episodes):
    """Windows over an HDF5 episode file in the stable-worldmodel layout, read from disk one window at a time.

    The file holds "ep_len" and "ep_offset" ([E]) and one dataset per column with a row per step.
    """

    def __init__(
        self, path: str | pathlib.Path, num_steps: int, frameskip: int = 1, keys: Sequence[str] | None = None
    ) -> None:
        """Reads the episode index and the actions; the other columns stay on disk.

        Args:
            path: The HDF5 file.
            num_steps: Steps per window, T.
            frameskip: Rows between two steps of a window.
            keys: The columns of a window. Every numeric column of the file when omitted.
        """

        self.path = str(path)
        self._file: Any = None
        h5py = _h5py()
        with h5py.File(self.path, "r") as file:
            numeric = [
                key for key, item in file.items() if isinstance(item, h5py.Dataset) and item.dtype.kind in "biuf"
            ]
            self.keys = list(keys or (key for key in numeric if key not in HDF5_INDEX))
            if missing := [key for key in ["action", *self.keys] if key not in file]:
                raise KeyError(f"{self.path} has no column {missing}; it has {sorted(set(file) - set(HDF5_INDEX))}")
            self._file = file
            super().__init__({}, file["ep_len"][:], num_steps, frameskip, file["ep_offset"][:])
        # each process opens its own handle on its first window, so loader workers never share this one.
        self._file = None

    def _columns(self) -> Mapping[str, Any]:
        if self._file is None:
            self._file = _h5py().File(self.path, "r")
        return {key: self._file[key] for key in dict.fromkeys(["action", *self.keys])}

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        window = super().__getitem__(index)
        return {key: window[key] for key in self.keys}

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_file": None}


def _h5py() -> Any:
    try:
        import h5py

        # registers the compression filters that published episode files are written with.
        import hdf5plugin  # noqa: F401
    except ImportError as error:
        raise ImportError('HDF5 episode files need the data extra: pip install "jepa-playground[data]"') from error
    return h5py


def load_episodes(
    path: str | pathlib.Path, num_steps: int, frameskip: int = 1, keys: Sequence[str] | None = None
) -> EpisodeDataset:
    """Opens the episode file at path with the backend its suffix names.

    Args:
        path: An HDF5 episode file (.h5 or .hdf5).
        num_steps: Steps per window, T.
        frameskip: Rows between two steps of a window.
        keys: The columns of a window. Every numeric column of the file when omitted.

    Returns:
        The windows of the file.
    """

    if pathlib.Path(path).suffix not in HDF5_SUFFIXES:
        raise ValueError(f"cannot tell the format of {path}: episode files end in {' or '.join(HDF5_SUFFIXES)}")
    return HDF5Episodes(path, num_steps, frameskip, keys)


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
    holds the same episodes out.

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
