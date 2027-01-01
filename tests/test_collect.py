"""Collecting episodes: what a row holds, that only the seed decides the data, continuing, and what is refused."""

import pathlib

import lance
import numpy as np
import pytest
import torch

from jepa_playground import collect, envs, policies
from jepa_playground.data import episodes
from jepa_playground.envs import toy_world
from jepa_playground.eval import world
from tests.conftest import run_cli
from tests.test_episodes import assert_same_windows, make_episodes
from tests.test_world_eval import PLAN, ExactToyModel


def run_collect(monkeypatch: pytest.MonkeyPatch, out: pathlib.Path, **settings: object) -> episodes.LanceEpisodes:
    """Runs the command, on a few short episodes of the toy world unless told otherwise, and opens the dataset."""

    chosen = {"env": "toy", "policy": "random", "episodes": 5, "max_steps": 6, "out": out, **settings}
    run_cli(monkeypatch, collect.main, *(f"{key}={value}" for key, value in chosen.items()))
    return episodes.load_episodes(out, num_steps=1)


def lengths(dataset: episodes.LanceEpisodes) -> list[int]:
    return torch.bincount(dataset.episode_ids).tolist()


@pytest.mark.parametrize(
    ("env_name", "size", "numbers"),
    [
        ("toy", 64, {"action": 2 * 2, "state": 2, "proprio": 2}),
        ("tworoom", 224, {"action": 2 * 2, "proprio": 2}),
        ("reacher", 224, {"action": 2 * 2, "observation": 6, "proprio": 4}),
        ("cube", 224, {"action": 2 * 5, "observation": 28, "proprio": 19}),
        ("scene", 224, {"action": 2 * 5, "observation": 40, "proprio": 19}),
        ("pusht", 224, {"action": 2 * 2, "state": 7, "proprio": 4}),
    ],
)
def test_a_window_holds_the_frames_actions_states_and_seed_of_its_steps(
    env_name: str, size: int, numbers: dict[str, int], tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "episodes.lance"
    run_collect(monkeypatch, out, env=env_name, episodes=2, seed=7)
    window = episodes.load_episodes(out, num_steps=2, frameskip=2)[0]

    assert {key: (tuple(column.shape), column.dtype) for key, column in window.items()} == {
        "pixels": ((2, size, size, 3), torch.uint8),
        "seed": ((2,), torch.int64),
        **{key: ((2, width), torch.float32) for key, width in numbers.items()},
    }
    assert window["seed"].tolist() == [7, 7]


def test_a_row_holds_what_was_seen_before_its_action(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = run_collect(monkeypatch, tmp_path / "episodes.lance", episodes=1, policy="expert", max_steps=100)
    rows = [dataset[index] for index in range(len(dataset))]

    assert len(rows) > 1
    for row, after in zip(rows, rows[1:], strict=False):
        assert torch.equal(toy_world.step(row["state"], row["action"]), after["state"])
    env = envs.make("toy", 1, seed=0).envs[0].unwrapped
    for row in rows:
        env._set_state(row["state"][0])  # type: ignore[attr-defined]
        assert np.array_equal(env.render(), row["pixels"][0])  # type: ignore[arg-type]


def test_the_last_row_of_an_episode_holds_where_it_ended_and_no_action(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = run_collect(monkeypatch, tmp_path / "episodes.lance", episodes=1, policy="expert", max_steps=100)
    *steps, last = (dataset[index] for index in range(len(dataset)))

    assert last["action"].isnan().all() and not any(row["action"].isnan().any() for row in steps)
    assert torch.equal(toy_world.step(steps[-1]["state"], steps[-1]["action"]), last["state"])


def test_an_episode_ends_at_its_goal_or_at_the_step_limit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reached = run_collect(monkeypatch, tmp_path / "expert.lance", policy="expert", max_steps=100)
    assert max(lengths(reached)) < 20 and len(set(lengths(reached))) > 1
    assert "100% reached the goal" in capsys.readouterr().out

    cut = run_collect(monkeypatch, tmp_path / "cut.lance", policy="expert", max_steps=2)
    # 2 steps and the row for where they led.
    assert lengths(cut) == [min(length, 3) for length in lengths(reached)]
    assert "100% reached the goal" not in capsys.readouterr().out


@pytest.mark.parametrize("policy", ["random", "expert"])
def test_the_number_of_environments_does_not_change_the_data(
    policy: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alone = run_collect(monkeypatch, tmp_path / "1.lance", policy=policy, noise=0.1, num_envs=1)
    together = run_collect(monkeypatch, tmp_path / "4.lance", policy=policy, noise=0.1, num_envs=4)

    assert_same_windows(together, alone)


def test_the_same_seed_gives_the_same_episodes_and_another_seed_others(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, again, moved = (
        run_collect(monkeypatch, tmp_path / f"{name}.lance", seed=seed)
        for name, seed in (("first", 0), ("again", 0), ("moved", 1))
    )

    assert_same_windows(again, first)
    # episode i is seeded with seed + i, so from seed 1 the first episode is the second one from seed 0.
    assert not torch.equal(moved[0]["pixels"], first[0]["pixels"])
    assert torch.equal(moved[0]["pixels"], first[lengths(first)[0]]["pixels"])


def test_a_stopped_collection_continues_to_the_same_dataset(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(collect, "EPISODES_PER_COMMIT", 2)
    whole = run_collect(monkeypatch, tmp_path / "whole.lance")
    capsys.readouterr()

    stopped = tmp_path / "stopped.lance"
    made = {"policy": "random", "noise": 0.0}
    progress = collect.collect(stopped, "toy", policies.make("random", "toy"), 5, max_steps=6, policy_settings=made)
    assert [(step.done, step.total) for step in (next(progress), next(progress))] == [(0, 5), (2, 5)]
    progress.close()
    assert len(episodes.load_episodes(stopped, num_steps=1).episodes) == 2

    continued = run_collect(monkeypatch, stopped)
    first, *lines, last = capsys.readouterr().out.splitlines()
    assert first == "collecting episodes 3 to 5 of toy, policy random"
    assert [line.split(" episodes, ")[0] for line in lines] == ["4 of 5", "5 of 5"]
    assert last == f"saved {stopped}"
    assert_same_windows(continued, whole)


def test_collecting_again_changes_nothing_and_says_so_and_more_episodes_are_added(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "episodes.lance"
    run_collect(monkeypatch, out)
    version = lance.dataset(out).version
    capsys.readouterr()

    run_collect(monkeypatch, out)
    assert capsys.readouterr().out == f"{out} already holds all 5 episodes\n"
    assert lance.dataset(out).version == version

    assert len(run_collect(monkeypatch, out, episodes=7).episodes) == 7


def test_a_dataset_the_episodes_do_not_belong_in_is_refused_and_left_alone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    held, other, without_note = (tmp_path / f"{name}.lance" for name in ("held", "other", "without_note"))
    run_collect(monkeypatch, held)
    episodes.append_episodes(other, make_episodes())
    seeded = [{**made, "seed": torch.full((len(made["action"]),), seed)} for seed, made in enumerate(make_episodes())]
    episodes.append_episodes(without_note, seeded)
    settings: tuple[tuple[pathlib.Path, dict[str, object], str], ...] = (
        (held, {"episodes": 4}, "already holds 5 episodes, more than the 4 asked for"),
        (held, {"episodes": 9, "seed": 3}, "does not hold the episodes that start at seed=3"),
        (held, {"episodes": 9, "env": "tworoom"}, "was collected with env=toy, not tworoom: give the same"),
        (held, {"episodes": 9, "policy": "expert"}, "was collected with policy=random, not expert"),
        (held, {"episodes": 9, "noise": 0.5, "max_steps": 7}, "with max_steps=6, not 7; noise=0.0, not 0.5"),
        (held, {"episodes": 9, "image_format": "jpeg"}, "was collected with image_format=png, not jpeg"),
        (other, {}, "it has no column ['seed']"),
        (without_note, {}, "was collected with env=None, not toy"),
    )
    for out, changed, message in settings:
        version = lance.dataset(out).version
        capsys.readouterr()
        with pytest.raises(SystemExit) as exit_info:
            run_collect(monkeypatch, out, **changed)
        assert exit_info.value.code == 2
        assert message in capsys.readouterr().err.splitlines()[-1]
        assert lance.dataset(out).version == version


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ("policy=random", "missing env=, episodes=, out="),
        ("env=pong policy=random episodes=1 out=x.lance", "unknown environment 'pong'; choose from ['cube', "),
        ("env=toy policy=clever episodes=1 out=x.lance", "unknown policy 'clever'; choose from ['expert', "),
        ("env=toy policy=random episodes=1 out=x.h5", "out=x.h5 does not end in .lance"),
        ("env=toy policy=random episodes=1 out=x.lance colour=red", "policy random takes no setting 'colour'"),
        ("env=toy policy=random episodes=1 out=x.lance run=runs/x", "policy random takes no setting 'run'"),
        ("env=toy policy=expert episodes=1 out=x.lance samples=8", "policy expert takes no setting 'samples'"),
        ("env=toy policy=planner episodes=1 out=x.lance", "policy planner needs run=, the run directory"),
        ("env=toy policy=planner run=gone episodes=1 out=x.lance", "gone/config.yaml does not exist; give a run"),
        ("env=toy policy=planner run=gone planner=sgd episodes=1 out=x.lance", "planner is 'sgd'; choose from cem, "),
        ("env=toy policy=planner run=gone colour=red episodes=1 out=x.lance", "Unknown config key colour. Keys "),
        ("env=toy policy=planner run=gone device=tpu episodes=1 out=x.lance", "Set it to auto, cuda, mps or cpu"),
        ("env=toy policy=random episodes=1 out=x.lance noise", "'noise' is not of the form key=value"),
        ("env=toy policy=random episodes=some out=x.lance", "episodes takes a whole number, not 'some'"),
        ("env=toy policy=random episodes=1 out=x.lance noise=loud", "noise takes a number, not 'loud'"),
        ("env=toy policy=random episodes=1 out=x.lance noise=-1", "noise must be a finite number of at least 0"),
        ("env=toy policy=random episodes=0 out=x.lance", "episodes must be at least 1, not 0"),
        ("env=toy policy=random episodes=1 out=x.lance num_envs=0", "num_envs must be at least 1, not 0"),
        ("env=toy policy=random episodes=1 out=x.lance max_steps=0", "max_steps must be at least 1, not 0"),
        ("env=toy policy=random episodes=1 out=x.lance seed=-1", "seed must be at least 0, not -1"),
        ("env=toy policy=random episodes=1 out=x.lance image_format=gif", "unknown image_format 'gif'; choose from ["),
    ],
)
def test_settings_that_cannot_work_exit_2_with_one_line(
    args: str,
    message: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, collect.main, *args.split())

    assert exit_info.value.code == 2
    # argparse wraps the usage line, so the message must be the only line after it.
    error = capsys.readouterr().err.split("main: error: ")[1]
    assert message in error and error.count("\n") == 1
    assert not list(tmp_path.iterdir())


def test_a_two_room_layout_is_rebuilt_from_a_row_of_the_dataset(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = run_collect(monkeypatch, tmp_path / "rooms.lance", env="tworoom", policy="expert", episodes=2)
    env = envs.make("tworoom", 1).envs[0].unwrapped

    # as world.plan_episodes sets an environment to the start of an episode.
    for index in (0, 3, len(dataset) - 1):
        row = dataset[index]
        env.reset(seed=int(row["seed"][0]))
        env._set_state(row["proprio"][0].numpy())  # type: ignore[attr-defined]
        assert np.array_equal(env.render(), row["pixels"][0])  # type: ignore[arg-type]


def test_planning_is_evaluated_on_a_collected_dataset(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "episodes.lance"
    run_collect(monkeypatch, out, episodes=8, max_steps=30)
    windows = episodes.load_episodes(out, num_steps=6)
    settings = {**PLAN, "episodes": 4, "goal_offset_steps": 5, "eval_budget": 10}

    metrics, _ = world.plan_episodes(
        ExactToyModel(),
        windows,
        settings,
        {"samples": 64, "topk": 8, "iterations": 5, "std": None},
        torch.device("cpu"),
    )

    assert metrics["success_rate"] == 1.0
