"""Episode windows: where they start, what a step holds, the action statistics, the split and the HDF5 backend."""

import pathlib
import pickle

import h5py
import pytest
import torch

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


def write_hdf5(path: pathlib.Path) -> pathlib.Path:
    made = make_episodes()
    lengths = torch.tensor(LENGTHS)
    with h5py.File(path, "w") as file:
        file["ep_len"] = lengths.numpy()
        file["ep_offset"] = (lengths.cumsum(0) - lengths).numpy()
        for key in made[0]:
            file[key] = torch.cat([episode[key] for episode in made]).numpy()
        file.create_dataset("task", data=["push"] * int(lengths.sum()), dtype=h5py.string_dtype())
    return path


@pytest.mark.parametrize(("num_steps", "frameskip"), [(3, 1), (2, 2), (1, 5), (4, 3)])
def test_every_window_stays_inside_one_episode_and_none_is_missing(num_steps: int, frameskip: int) -> None:
    dataset = episodes.Episodes.from_episodes(make_episodes(), num_steps, frameskip)
    span = num_steps * frameskip
    assert len(dataset) == sum(max(0, length - span + 1) for length in LENGTHS)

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


def test_an_hdf5_file_gives_the_windows_of_the_same_episodes_in_memory(tmp_path: pathlib.Path) -> None:
    in_memory = episodes.Episodes.from_episodes(make_episodes(), num_steps=2, frameskip=2)
    on_disk = episodes.load_episodes(write_hdf5(tmp_path / "episodes.h5"), num_steps=2, frameskip=2)

    assert len(on_disk) == len(in_memory)
    assert torch.equal(on_disk.episode_ids, in_memory.episode_ids)
    torch.testing.assert_close(on_disk.action_mean, in_memory.action_mean)
    torch.testing.assert_close(on_disk.action_std, in_memory.action_std)
    for index in range(len(in_memory)):
        window = on_disk[index]
        # the text column of the file is left out.
        assert window.keys() == in_memory[index].keys()
        for key, expected in in_memory[index].items():
            torch.testing.assert_close(window[key], expected, equal_nan=True)


def test_an_hdf5_file_with_a_group_gives_the_windows_of_its_numeric_columns(tmp_path: pathlib.Path) -> None:
    path = write_hdf5(tmp_path / "episodes.h5")
    with h5py.File(path, "a") as file:
        file.create_group("metadata")

    assert episodes.load_episodes(path, num_steps=2)[0].keys() == {"pixels", "action", "state"}


def test_an_hdf5_file_that_is_refused_is_closed_again(tmp_path: pathlib.Path) -> None:
    path = write_hdf5(tmp_path / "episodes.h5")
    with pytest.raises(KeyError, match="proprio") as error:
        episodes.load_episodes(path, num_steps=2, keys=["pixels", "proprio"])

    # HDF5 refuses to open a file for writing while this process still reads it, even while the error is kept.
    h5py.File(path, "a").close()
    assert error.value


def test_an_hdf5_dataset_can_be_sent_to_a_loader_worker_after_it_was_read(tmp_path: pathlib.Path) -> None:
    dataset = episodes.load_episodes(write_hdf5(tmp_path / "episodes.h5"), num_steps=3, keys=["pixels"])
    first = dataset[0]
    assert first.keys() == {"pixels"}

    copy = pickle.loads(pickle.dumps(dataset))
    assert torch.equal(copy[0]["pixels"], first["pixels"])


def test_a_missing_column_and_an_unknown_file_type_are_named(tmp_path: pathlib.Path) -> None:
    path = write_hdf5(tmp_path / "episodes.h5")
    with pytest.raises(KeyError, match="proprio"):
        episodes.load_episodes(path, num_steps=2, keys=["pixels", "proprio"])
    with pytest.raises(ValueError, match=".h5 or .hdf5"):
        episodes.load_episodes(tmp_path / "episodes.zarr", num_steps=2)
