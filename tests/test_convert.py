"""Converting an HDF5 episode file to Lance: what is kept, continuing a stopped run and what is refused."""

import pathlib
import sys

import h5py
import lance
import pytest
import torch

from jepa_playground.data import convert, episodes
from tests.test_episodes import LENGTHS, assert_same_windows, make_episodes


def write_hdf5(path: pathlib.Path, made: list[dict[str, torch.Tensor]]) -> pathlib.Path:
    """Writes episodes in the stable-worldmodel layout, with a text column and a group a conversion leaves out."""

    lengths = torch.tensor([len(episode["action"]) for episode in made])
    with h5py.File(path, "w") as file:
        file["ep_len"] = lengths.numpy()
        file["ep_offset"] = (lengths.cumsum(0) - lengths).numpy()
        file["episode_idx"] = torch.arange(len(made)).repeat_interleave(lengths).numpy()
        file["step_idx"] = torch.cat([torch.arange(length) for length in lengths]).numpy()
        for key in made[0]:
            file[key] = torch.cat([episode[key] for episode in made]).numpy()
        file.create_dataset("task", data=["push"] * int(lengths.sum()), dtype=h5py.string_dtype())
        file.create_group("metadata")
    return path


@pytest.fixture
def source(tmp_path: pathlib.Path) -> pathlib.Path:
    return write_hdf5(tmp_path / "episodes.h5", make_episodes())


def run_convert(monkeypatch: pytest.MonkeyPatch, *args: object) -> None:
    monkeypatch.setattr(sys, "argv", ["convert", *map(str, args)])
    convert.main()


def test_a_converted_file_gives_the_windows_of_its_episodes(
    source: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    destination = tmp_path / "episodes.lance"
    run_convert(monkeypatch, source, destination)

    in_memory = episodes.Episodes.from_episodes(make_episodes(), num_steps=2, frameskip=2)
    assert_same_windows(episodes.load_episodes(destination, num_steps=2, frameskip=2), in_memory)
    first, progress, last = capsys.readouterr().out.splitlines()
    assert first == f"converting episodes 1 to 4 of {source}"
    assert progress.startswith("4 of 4 episodes, ") and progress.endswith("0:00:00 left")
    assert last == f"saved {destination}"


def test_a_stopped_conversion_continues_to_the_same_dataset(
    source: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(convert, "EPISODES_PER_COMMIT", 1)
    whole, stopped = tmp_path / "whole.lance", tmp_path / "stopped.lance"
    run_convert(monkeypatch, source, whole)
    capsys.readouterr()

    progress = convert.convert(source, stopped)
    assert [next(progress) for _ in range(3)] == [(0, 4), (1, 4), (2, 4)]
    progress.close()
    assert len(episodes.load_episodes(stopped, num_steps=1)) == sum(LENGTHS[:2])

    run_convert(monkeypatch, source, stopped)
    assert capsys.readouterr().out.startswith("converting episodes 3 to 4 of ")
    assert_same_windows(episodes.load_episodes(stopped, num_steps=1), episodes.load_episodes(whole, num_steps=1))


def test_converting_again_changes_nothing_and_says_so(
    source: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    destination = tmp_path / "episodes.lance"
    run_convert(monkeypatch, source, destination)
    version = lance.dataset(destination).version
    capsys.readouterr()

    run_convert(monkeypatch, source, destination)

    assert capsys.readouterr().out == f"{destination} already holds all 4 episodes of {source}\n"
    assert lance.dataset(destination).version == version


def other_lengths() -> list[dict[str, torch.Tensor]]:
    return make_episodes()[1:]


def other_actions() -> list[dict[str, torch.Tensor]]:
    return [{**episode, "action": episode["action"] + 1} for episode in make_episodes()[:2]]


def more_episodes() -> list[dict[str, torch.Tensor]]:
    return make_episodes() + make_episodes()


@pytest.mark.parametrize("held", [other_lengths, other_actions, more_episodes])
def test_a_destination_that_holds_other_episodes_is_refused_and_left_alone(
    held: object,
    source: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    destination = tmp_path / "episodes.lance"
    episodes.append_episodes(destination, held())  # type: ignore[operator]

    with pytest.raises(SystemExit) as exit_info:
        run_convert(monkeypatch, source, destination)

    assert exit_info.value.code == 2
    assert "does not hold the first episodes of" in capsys.readouterr().err.splitlines()[-1]
    assert lance.dataset(destination).version == 1


def test_a_source_or_destination_that_cannot_work_exits_2_with_one_line(
    source: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    text = tmp_path / "text.h5"
    text.write_text("not HDF5")
    flat = tmp_path / "flat.h5"
    with h5py.File(flat, "w") as file:
        file["action"] = torch.zeros(3, 2).numpy()
    destination = tmp_path / "new.lance"

    for args, message in (
        ((tmp_path / "missing.h5", destination), "is not a file"),
        ((tmp_path, destination), "is not a file"),
        ((text, destination), "cannot read"),
        ((flat, destination), "it has no numeric dataset ['ep_len', 'ep_offset']"),
        ((source, tmp_path / "new.zarr"), "does not end in .lance"),
    ):
        with pytest.raises(SystemExit) as exit_info:
            run_convert(monkeypatch, *args)
        assert exit_info.value.code == 2
        # argparse wraps the usage line, so the message must be the only line after it.
        error = capsys.readouterr().err.split("convert: error: ")[1]
        assert message in error and error.count("\n") == 1
    assert not destination.exists()


def test_converting_without_the_data_extra_names_it(
    source: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "h5py", None)

    with pytest.raises(SystemExit):
        run_convert(monkeypatch, source, tmp_path / "episodes.lance")
    assert "jepa-playground[data]" in capsys.readouterr().err.splitlines()[-1]
