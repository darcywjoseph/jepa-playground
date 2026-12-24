"""Collects episodes of an environment, played by a policy, into a Lance episode dataset.

Usage:
    jepa-playground collect env=tworoom policy=expert episodes=1000 out=data/tworoom.lance
    jepa-playground collect env=tworoom policy=planner run=runs/lewm_tworoom episodes=100 out=data/planned.lance
"""

import argparse
import contextlib
import datetime
import json
import pathlib
import time
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from typing import Any, Literal, NamedTuple

import numpy as np
import torch
from torch import Tensor

from jepa_playground import envs, policies
from jepa_playground.data.episodes import IMAGE_ENCODERS, LanceColumn, append_episodes, note_of, open_lance
from jepa_playground.policies.common import Policy

# a stopped collection loses at most this many episodes.
EPISODES_PER_COMMIT = 100
# keeps a policy's random numbers apart from the environment's, which are drawn from the episode's seed itself.
POLICY_STREAM = 1


class Progress(NamedTuple):
    """How far a collection is."""

    done: int  # episodes the dataset holds
    total: int  # episodes it was asked to hold
    successes: int  # episodes added by this call that reached their goal


def collect(
    out: pathlib.Path,
    env_name: str,
    policy: Policy,
    episodes: int,
    seed: int = 0,
    num_envs: int = 16,
    max_steps: int | None = None,
    image_format: Literal["png", "jpeg"] = "png",
    policy_settings: Mapping[str, Any] | None = None,
) -> Generator[Progress, None, None]:
    """Plays the episodes that out does not hold yet and adds them, EPISODES_PER_COMMIT at a time.

    The work is done as the result is iterated. Stopping early leaves what was committed, and a later call continues
    from there. Episode i is played from seed + i alone, so the data does not depend on num_envs or on such stops. A
    policy that runs a model is the exception: how many episodes the model sees at once changes its rounding, which can
    change an action. Its data repeats exactly for the same episodes and num_envs, stopped or not.

    A row holds what was seen before a step and the action then taken: "pixels", "action", the environment's state
    column, "proprio" if the environment reports it, and "seed", which resets the environment to the same layout. The
    last row of an episode holds what its last action led to, the goal if it was reached, and NaN for the action.
    A dataset is continued only with the settings it was begun with, which it keeps. One collected before it kept
    them, or before that last row existed, is not continued.

    Args:
        out: The Lance dataset, created if missing.
        env_name: A key of jepa_playground.envs.ENVS.
        policy: Chooses the actions; jepa_playground.policies.make gives one by name.
        episodes: How many episodes out is to hold in the end.
        seed: The seed of the first episode.
        num_envs: Episodes played side by side and held in memory at once.
        max_steps: Ends an episode that has not reached its goal. The environment's own limit when omitted.
        image_format: How images are encoded. "png" keeps every pixel as it is, "jpeg" is smaller.
        policy_settings: What made the policy, such as its name and noise, to keep with the other settings.

    Yields:
        The progress, once before the first commit and after each one.

    Raises:
        ValueError: if an argument is out of range, or out holds more episodes than asked for, episodes of other seeds
            or other columns, or episodes collected with other settings.
    """

    env = envs.find(env_name)
    max_steps = env.max_steps if max_steps is None else max_steps
    for name, value, least in (
        ("episodes", episodes, 1),
        ("num_envs", num_envs, 1),
        ("max_steps", max_steps, 1),
        ("seed", seed, 0),
    ):
        if value < least:
            raise ValueError(f"{name} must be at least {least}, not {value}")

    settings = {"env": env_name, "max_steps": max_steps, "image_format": image_format, **(policy_settings or {})}
    note = json.dumps(settings, sort_keys=True)
    done = _count_collected(out, seed, note)
    if done > episodes:
        raise ValueError(f"{out} already holds {done} episodes, more than the {episodes} asked for")
    successes = 0

    def played(first: int, stop: int) -> Iterator[dict[str, Tensor]]:
        nonlocal successes
        for start in range(first, stop, num_envs):
            seeds = range(seed + start, seed + min(start + num_envs, stop))
            for episode, success in play_episodes(env_name, policy, seeds, max_steps):
                successes += success
                yield episode

    yield Progress(done, episodes, successes)
    while done < episodes:
        stop = min(done + EPISODES_PER_COMMIT, episodes)
        append_episodes(out, played(done, stop), image_format, note)
        done = stop
        yield Progress(done, episodes, successes)


def play_episodes(
    env_name: str, policy: Policy, seeds: Sequence[int], max_steps: int
) -> list[tuple[dict[str, Tensor], bool]]:
    """Plays one episode per seed, side by side, each until it succeeds or has taken max_steps.

    Returns:
        For each seed, the episode as columns with a row per step and one more for where it ended, whose action is
        NaN, and whether it reached its goal.
    """

    generators = [np.random.default_rng([seed, POLICY_STREAM]) for seed in seeds]
    rows: list[list[dict[str, Any]]] = [[] for _ in seeds]
    success = np.zeros(len(seeds), dtype=bool)
    with contextlib.closing(envs.make(env_name, len(seeds))) as env:
        entry = envs.find(env_name)
        column = entry.state_column
        options = None if entry.goal_state is None else {"goal_state": np.array(entry.goal_state)}
        seen = [
            _state(column, *single.reset(seed=seed, options=options))
            for single, seed in zip(env.envs, seeds, strict=True)
        ]

        def add_row(index: int, action: np.ndarray) -> None:
            pixels = env.envs[index].render()
            rows[index].append({"pixels": pixels, "action": action, **seen[index], "seed": seeds[index]})

        played = policy(env, generators)
        for _ in range(max_steps):
            actions = next(played)
            for index, single in enumerate(env.envs):
                # a finished environment is left alone: Gymnasium refuses to step it before a reset.
                if success[index]:
                    continue
                add_row(index, actions[index])
                observation, _, success[index], _, info = single.step(actions[index])
                seen[index] = _state(column, observation, info)
            if success.all():
                break
        for index in range(len(seeds)):
            add_row(index, np.full_like(rows[index][-1]["action"], np.nan))
    episodes = [
        {key: torch.from_numpy(np.stack([row[key] for row in episode])) for key in episode[0]} for episode in rows
    ]
    return list(zip(episodes, success.tolist(), strict=True))


def _state(column: str, observation: Any, info: dict[str, Any]) -> dict[str, np.ndarray]:
    """Returns the state column and "proprio", float32, from the observation if it names its parts, else the info."""

    source = observation if isinstance(observation, dict) else info
    return {
        key: np.asarray(source[key], dtype=np.float32) for key in (column, "proprio") if key == column or key in source
    }


def _count_collected(out: pathlib.Path, seed: int, note: str) -> int:
    """Returns how many episodes out holds.

    Raises:
        ValueError: if they are not the ones that start at seed, or were not collected with the settings in note.
    """

    dataset = open_lance(out)
    if dataset is None:
        return 0
    if missing := {"episode_idx", "seed"} - set(dataset.schema.names):
        raise ValueError(f"{out} was not made by this command: it has no column {sorted(missing)}")
    if (found := note_of(dataset)) is None:
        raise ValueError(f"{out} was collected by an older version and cannot be continued: give another out")
    if found != note:
        held, given = json.loads(found), json.loads(note)
        differing = (key for key in sorted({*held, *given}) if held.get(key) != given.get(key))
        differs = "; ".join(f"{key}={held.get(key)}, not {given.get(key)}" for key in differing)
        raise ValueError(f"{out} was collected with {differs}: give the same settings or another out")
    count = int(LanceColumn(dataset, "episode_idx")[:].max()) + 1
    seeds = LanceColumn(dataset, "seed")[:].unique_consecutive()
    if not torch.equal(seeds, torch.arange(seed, seed + count)):
        raise ValueError(f"{out} does not hold the episodes that start at seed={seed}: give another seed or out")
    return count


class Setting(NamedTuple):
    """A key=value argument: how its value is read, its default and its help."""

    read: Callable[[str], Any]
    default: Any
    help: str


PLANNER_HELP = """\
policy=planner needs run=, the run directory of a world model, and plans to the goal of each episode with it. It also
takes device= (auto, cuda, mps or cpu) and the planning settings of `jepa-playground eval <run> plan`, with the same
defaults: planner=, horizon=, receding_horizon=, action_prior= and those of the planner, such as samples= for cem."""
CONTINUE_HELP = "Run a stopped collection again to continue it, or with more episodes to add to it."

REQUIRED = object()
SETTINGS = {
    "env": Setting(str, REQUIRED, f"the environment: {', '.join(envs.ENVS)}"),
    "policy": Setting(str, REQUIRED, f"what chooses the actions: {', '.join(policies.POLICIES)}"),
    "episodes": Setting(int, REQUIRED, "how many episodes the dataset is to hold"),
    "out": Setting(pathlib.Path, REQUIRED, "the Lance dataset to write, ending in .lance"),
    "noise": Setting(float, 0.0, "spread of Gaussian noise on each action, as a share of the action range"),
    "seed": Setting(int, 0, "seed of the first episode; the next one has the seed after it"),
    "num_envs": Setting(int, 16, "episodes played side by side; it changes no data, except a planner's by rounding"),
    "max_steps": Setting(int, None, "ends an episode that has not reached its goal (default: the environment's)"),
    "image_format": Setting(str, "png", "png keeps every pixel as it is, jpeg is smaller"),
}


def parse_settings(args: Sequence[str]) -> tuple[dict[str, Any], list[str]]:
    """Reads key=value arguments into a value for each of SETTINGS, or raises ValueError on one that does not fit.

    Returns:
        (the settings, the arguments whose key is not one of them, for the policy to read).
    """

    given, rest = {}, []
    for arg in args:
        key, equals, text = arg.partition("=")
        if not equals:
            raise ValueError(f"{arg!r} is not of the form key=value")
        if key not in SETTINGS:
            rest.append(arg)
            continue
        read = SETTINGS[key].read
        try:
            given[key] = read(text)
        except ValueError:
            raise ValueError(f"{key} takes a {'whole ' * (read is int)}number, not {text!r}") from None
    settings = {key: given.get(key, setting.default) for key, setting in SETTINGS.items()}
    if missing := [key for key, value in settings.items() if value is REQUIRED]:
        raise ValueError(f"missing {', '.join(f'{key}=' for key in missing)}")
    if settings["out"].suffix != ".lance":
        raise ValueError(f"out={settings['out']} does not end in .lance")
    if settings["image_format"] not in IMAGE_ENCODERS:
        raise ValueError(f"unknown image_format {settings['image_format']!r}; choose from {sorted(IMAGE_ENCODERS)}")
    return settings, rest


def _settings_help() -> str:
    lines = ["settings:"]
    for key, setting in SETTINGS.items():
        default = "" if setting.default in (REQUIRED, None) else f" (default: {setting.default})"
        lines.append(f"  {key:<14}{setting.help}{default}")
    return "\n".join([*lines, "", PLANNER_HELP, "", CONTINUE_HELP])


def main() -> None:
    """Collects what the command line asks for, and prints how far it is after each commit."""

    parser = argparse.ArgumentParser(
        description=__doc__, epilog=_settings_help(), formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("settings", nargs="*", metavar="key=value", help="a setting from the list below")
    args = parser.parse_args().settings

    try:
        settings, policy_settings = parse_settings(args)
        out, episodes = settings["out"], settings["episodes"]
        env_name, policy_name, noise = settings.pop("env"), settings.pop("policy"), settings.pop("noise")
        envs.find(env_name)
        policy = policies.make(policy_name, env_name, noise, policy_settings)
        # the device changes no data but a planner's rounding, so a collection may continue on another.
        kept = sorted(setting for setting in policy_settings if not setting.startswith("device="))
        made = {"policy": policy_name, "noise": noise, "policy_settings": kept}
        progress = collect(env_name=env_name, policy=policy, policy_settings=made, **settings)
        held = next(progress).done
        if held == episodes:
            print(f"{out} already holds all {episodes} episodes")
            return
        print(f"collecting episodes {held + 1} to {episodes} of {env_name}, policy {policy_name}", flush=True)
        start = time.monotonic()
        for done, total, successes in progress:
            added = done - held
            rate = added / (time.monotonic() - start)
            left = datetime.timedelta(seconds=round((total - done) / rate))
            success = f"{successes / added:.0%} reached the goal"
            print(f"{done} of {total} episodes, {rate:.1f} per second, {left} left, {success}", flush=True)
    except (FileNotFoundError, ImportError, ValueError) as error:
        parser.error(str(error))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
