"""Episode windows: where they start, what a step holds, the action statistics, the split and Lance datasets."""

import pathlib
import sys
import threading
from collections.abc import Iterator
from typing import Any

import lance
import pyarrow
import pytest
import torch
from torch.utils.data import DataLoader

from jepa_playground.data import episodes

LENGTHS = [7, 2, 5, 9]


def make_episodes() -> list[dict[str, torch.Tensor]]:
    """Episodes whose "state" row is (episode, step), so a window shows where it came from."""

    generator = torch.Generator().manual_seed(0)
    made = []
    for episode, length in enumerate(LENGTHS):
        state = torch.stack([torch.full((length,), episode), torch.arange(length)], dim=1)
        action = torch.randn(length, 2, generator=generator)
        # as in the published files, the last step of an episode has no action.
        action[-1] = torch.nan
        pixels = torch.randint(0, 256, (length, 4, 4, 3), dtype=torch.uint8, generator=generator)
        made.append({"pixels": pixels, "action": action, "state": state})
    return made


def write_lance(path: pathlib.Path, **options: Any) -> pathlib.Path:
    episodes.append_episodes(path, make_episodes(), **options)
    return path


def assert_same_windows(dataset: episodes.EpisodeDataset, expected: episodes.EpisodeDataset) -> None:
    """Checks that two datasets hold the same windows, bit for bit, of the same episodes."""

    assert len(dataset) == len(expected)
    assert torch.equal(dataset.episode_ids, expected.episode_ids)
    torch.testing.assert_close(dataset.action_mean, expected.action_mean)
    torch.testing.assert_close(dataset.action_std, expected.action_std)
    for index in range(len(expected)):
        torch.testing.assert_close(dataset[index], expected[index], rtol=0, atol=0, equal_nan=True)


WINDOWS = pytest.mark.parametrize(("num_steps", "frameskip"), [(3, 1), (2, 2), (1, 5), (4, 3)])


@WINDOWS
def test_every_window_stays_inside_one_episode_and_none_is_missing(num_steps: int, frameskip: int) -> None:
    dataset = episodes.Episodes.from_episodes(make_episodes(), num_steps, frameskip)
    span = num_steps * frameskip
    # a window starts wherever its last step is still a row of the episode.
    assert len(dataset) == sum(max(0, length - (num_steps - 1) * frameskip) for length in LENGTHS)

    seen = set()
    for index in range(len(dataset)):
        episode, step = dataset[index]["state"].unbind(dim=1)
        assert (episode == dataset.episode_ids[index]).all()
        assert step.tolist() == list(range(int(step[0]), int(step[0]) + span, frameskip))
        seen.add((int(episode[0]), int(step[0])))
    assert len(seen) == len(dataset)


def test_a_step_holds_its_frame_and_the_actions_taken_until_the_next_step() -> None:
    made = make_episodes()
    window = episodes.Episodes.from_episodes(made, num_steps=2, frameskip=3)[1]

    assert window["pixels"].dtype == torch.uint8
    assert torch.equal(window["pixels"], made[0]["pixels"][[1, 4]])
    assert window["action"].shape == (2, 6)
    assert torch.equal(window["action"][0], made[0]["action"][1:4].flatten())
    # the window ends on the last step of its episode, whose missing action is returned as stored.
    assert torch.equal(window["action"][1, :4], made[0]["action"][4:6].flatten())
    assert window["action"][1, 4:].isnan().all()


def test_a_window_can_end_on_the_last_row_of_its_episode_and_takes_no_action_from_the_next() -> None:
    made = make_episodes()
    window = episodes.Episodes.from_episodes(made, num_steps=2, frameskip=3)[3]

    assert torch.equal(window["pixels"], made[0]["pixels"][[3, 6]])
    assert torch.equal(window["action"][0], made[0]["action"][3:6].flatten())
    assert window["action"].shape == (2, 6) and window["action"][1].isnan().all()


def test_action_statistics_are_those_of_every_step_that_has_an_action() -> None:
    made = make_episodes()
    dataset = episodes.Episodes.from_episodes(made, num_steps=2, frameskip=2)
    actions = torch.cat([episode["action"][:-1] for episode in made])

    torch.testing.assert_close(dataset.action_mean, actions.mean(dim=0).repeat(2))
    torch.testing.assert_close(dataset.action_std, actions.std(dim=0).repeat(2))
    assert dataset.action_mean.shape == dataset[0]["action"].shape[1:]


def test_a_split_puts_each_episode_on_one_side_and_is_fixed_by_its_seed() -> None:
    dataset = episodes.Episodes.from_episodes(make_episodes(), num_steps=2)
    train, test = episodes.split_episodes(dataset, test_fraction=1 / 3)
    train_episodes = set(dataset.episode_ids[train.indices].tolist())
    test_episodes = set(dataset.episode_ids[test.indices].tolist())

    assert len(test_episodes) == 1
    assert not train_episodes & test_episodes
    assert sorted([*train.indices, *test.indices]) == list(range(len(dataset)))
    assert episodes.split_episodes(dataset, test_fraction=1 / 3)[1].indices == test.indices
    assert test[0]["pixels"].shape == (2, 4, 4, 3)


def test_a_split_holds_out_the_same_episodes_whatever_the_window_length() -> None:
    made = make_episodes()
    held_out = []
    for num_steps, frameskip in [(1, 1), (2, 2), (5, 1), (3, 3)]:
        dataset = episodes.Episodes.from_episodes(made, num_steps, frameskip)
        train, test = episodes.split_episodes(dataset, test_fraction=0.5, seed=3)
        assert sorted([*train.episodes.tolist(), *test.episodes.tolist()]) == list(range(len(LENGTHS)))
        assert set(test.episode_ids.tolist()) <= set(test.episodes.tolist())
        held_out.append(test.episodes.tolist())

    assert all(episode_set == held_out[0] for episode_set in held_out)


@pytest.mark.parametrize("test_fraction", [0.1, 0.9])
def test_a_split_refuses_a_fraction_that_leaves_one_side_without_episodes(test_fraction: float) -> None:
    dataset = episodes.Episodes.from_episodes(make_episodes(), num_steps=2)

    with pytest.raises(ValueError, match="test_fraction"):
        episodes.split_episodes(dataset, test_fraction)
    assert len(episodes.split_episodes(dataset, test_fraction=0)[1]) == 0


def test_a_split_of_a_split_stays_inside_its_episodes() -> None:
    dataset = episodes.Episodes.from_episodes(make_episodes(), num_steps=2)
    _, test = episodes.split_episodes(dataset, test_fraction=0.5)
    first, second = episodes.split_episodes(test, test_fraction=0.5)

    assert sorted([*first.episodes.tolist(), *second.episodes.tolist()]) == sorted(test.episodes.tolist())
    assert len(first) + len(second) == len(test)


@WINDOWS
def test_a_lance_dataset_gives_the_windows_of_the_same_episodes_in_memory(
    num_steps: int, frameskip: int, tmp_path: pathlib.Path
) -> None:
    in_memory = episodes.Episodes.from_episodes(make_episodes(), num_steps, frameskip)
    path = write_lance(tmp_path / "episodes.lance")
    assert_same_windows(episodes.load_episodes(path, num_steps, frameskip), in_memory)


@pytest.mark.parametrize("name", ["push t.h5", "push t.hdf5"])
def test_an_hdf5_file_is_refused_with_the_command_that_converts_it(name: str, tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError) as error:
        episodes.load_episodes(tmp_path / name, num_steps=2)

    command = f"jepa-playground convert '{tmp_path / name}' '{tmp_path / 'push t.lance'}'"
    assert str(error.value) == f"{tmp_path / name} is an HDF5 file: convert it first with `{command}`"


def test_an_unknown_file_type_is_refused(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="ends in .lance"):
        episodes.load_episodes(tmp_path / "episodes.zarr", num_steps=2)


def test_appending_twice_gives_the_dataset_that_writing_once_does(tmp_path: pathlib.Path) -> None:
    made = make_episodes()
    episodes.append_episodes(tmp_path / "twice.lance", made[:1])
    episodes.append_episodes(tmp_path / "twice.lance", made[1:])
    once = write_lance(tmp_path / "once.lance")

    assert_same_windows(
        episodes.load_episodes(tmp_path / "twice.lance", num_steps=2), episodes.load_episodes(once, num_steps=2)
    )
    index = ["episode_idx", "step_idx"]
    twice = lance.dataset(tmp_path / "twice.lance").to_table(columns=index)
    assert twice == lance.dataset(once).to_table(columns=index)
    assert twice["episode_idx"].to_pylist() == [
        episode for episode, length in enumerate(LENGTHS) for _ in range(length)
    ]
    assert twice["step_idx"].to_pylist() == [step for length in LENGTHS for step in range(length)]


def test_images_stored_as_jpeg_are_read_as_frames(tmp_path: pathlib.Path) -> None:
    path = write_lance(tmp_path / "episodes.lance", image_format="jpeg")
    # a JPEG file starts with these two bytes.
    assert lance.dataset(path).take([0])["pixels"][0].as_py().startswith(b"\xff\xd8")

    pixels = episodes.load_episodes(path, num_steps=2, frameskip=2)[0]["pixels"]
    assert pixels.dtype == torch.uint8 and pixels.shape == (2, 4, 4, 3)


def test_keys_name_the_columns_of_a_window_from_a_lance_dataset(tmp_path: pathlib.Path) -> None:
    path = write_lance(tmp_path / "episodes.lance")

    assert episodes.load_episodes(path, num_steps=2, keys=["pixels"])[0].keys() == {"pixels"}
    with pytest.raises(KeyError, match="proprio"):
        episodes.load_episodes(path, num_steps=2, keys=["proprio"])


def test_a_lance_dataset_not_grouped_by_episode_is_refused(tmp_path: pathlib.Path) -> None:
    rows = {
        "episode_idx": [0, 1, 0],
        "action": pyarrow.array([[0.0], [1.0], [2.0]], pyarrow.list_(pyarrow.float32(), 1)),
    }
    lance.write_dataset(pyarrow.table(rows), tmp_path / "episodes.lance")

    with pytest.raises(ValueError, match="not grouped by episode"):
        episodes.load_episodes(tmp_path / "episodes.lance", num_steps=1)


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"proprio": torch.zeros(7, 4)}, "proprio"),
        ({"action": torch.zeros(7, 3)}, "which holds"),
        ({"action": torch.zeros(6, 2)}, "a row per step"),
        ({"pixels": torch.zeros(7, 4, 4, 3)}, "cannot store column 'pixels'"),
    ],
)
def test_an_episode_that_does_not_fit_is_refused_and_nothing_is_added(
    changed: dict[str, torch.Tensor], message: str, tmp_path: pathlib.Path
) -> None:
    path = write_lance(tmp_path / "episodes.lance")
    first = make_episodes()[0]

    with pytest.raises(ValueError, match=message):
        episodes.append_episodes(path, [first, {**first, **changed}])
    assert len(episodes.load_episodes(path, num_steps=1)) == sum(LENGTHS)


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_an_append_whose_episodes_fail_or_are_interrupted_midway_leaves_the_dataset_as_it_was(
    error: type[BaseException], tmp_path: pathlib.Path
) -> None:
    path = write_lance(tmp_path / "episodes.lance")
    version = lance.dataset(path).version

    def failing() -> Iterator[dict[str, torch.Tensor]]:
        yield from make_episodes()
        raise error("the simulator stopped")

    with pytest.raises(error, match="^the simulator stopped$"):
        episodes.append_episodes(path, failing())
    assert lance.dataset(path).version == version
    in_memory = episodes.Episodes.from_episodes(make_episodes(), num_steps=1)
    assert_same_windows(episodes.load_episodes(path, num_steps=1), in_memory)


def test_episodes_are_read_on_the_thread_that_appends_them(tmp_path: pathlib.Path) -> None:
    readers = []

    def watched() -> Iterator[dict[str, torch.Tensor]]:
        for episode in make_episodes():
            readers.append(threading.get_ident())
            yield episode

    episodes.append_episodes(tmp_path / "episodes.lance", watched())
    assert set(readers) == {threading.get_ident()}


def test_appending_no_episodes_changes_nothing(tmp_path: pathlib.Path) -> None:
    path = write_lance(tmp_path / "episodes.lance")
    episodes.append_episodes(path, iter([]))

    assert len(episodes.load_episodes(path, num_steps=1)) == sum(LENGTHS)


def test_episodes_can_be_written_where_a_first_write_was_cut_short(tmp_path: pathlib.Path) -> None:
    (tmp_path / "episodes.lance" / "data").mkdir(parents=True)

    assert len(episodes.load_episodes(write_lance(tmp_path / "episodes.lance"), num_steps=1)) == sum(LENGTHS)


def test_loader_workers_read_a_lance_dataset_the_parent_has_read(tmp_path: pathlib.Path) -> None:
    dataset = episodes.load_episodes(write_lance(tmp_path / "episodes.lance"), num_steps=2, keys=["pixels", "state"])
    expected = [dataset[index] for index in range(len(dataset))]

    loader: DataLoader = DataLoader(
        dataset,  # type: ignore[arg-type]
        batch_size=None,
        num_workers=2,
        multiprocessing_context=episodes.WORKER_START_METHOD,
    )
    torch.testing.assert_close(list(loader), expected, rtol=0, atol=0)


@pytest.mark.filterwarnings("ignore:lance is not fork-safe", "ignore:.*fork:DeprecationWarning")
def test_a_forked_loader_worker_is_told_how_to_read_lance(tmp_path: pathlib.Path) -> None:
    dataset = episodes.load_episodes(write_lance(tmp_path / "episodes.lance"), num_steps=2)

    loader: DataLoader = DataLoader(dataset, num_workers=1, multiprocessing_context="fork")  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match=f'multiprocessing_context="{episodes.WORKER_START_METHOD}"'):
        next(iter(loader))


def test_a_dataset_that_is_not_there_is_named_in_one_line(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError, match=f"^there is no episode dataset at {tmp_path / 'moved.lance'}$"):
        episodes.load_episodes(tmp_path / "moved.lance", num_steps=2)


def test_lance_without_the_data_extra_names_it(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write_lance(tmp_path / "episodes.lance")
    monkeypatch.setitem(sys.modules, "lance", None)

    with pytest.raises(ImportError, match=r"jepa-playground\[data\]"):
        episodes.load_episodes(path, num_steps=2)
