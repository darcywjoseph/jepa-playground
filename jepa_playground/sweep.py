"""Train every combination of a grid of settings and seeds, one run after another."""

import argparse
import copy
import functools
import itertools
import json
import math
import operator
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from typing import Any

import yaml

from jepa_playground import components, run, training, variants
from jepa_playground.config import Loader, apply_override, compared, config_file, load_config

GRID_KEYS = ("config", "settings", "seeds")
SET_BY_SWEEP = ("run.name", "run.seed", "run.resume")

GRID_HELP = """\
the grid file:
  config: ijepa/cifar10_IJEPA     # a YAML config file, or the name of a shipped config
  settings:                       # optional; a list of values for each config key
    model.depth: [4, 6]
    optimization.lr: [1e-3, 3e-4]
    optimization.epochs: [100]    # one value is the same in every run and left out of the names
  seeds: [0, 1, 2]

The first run of this grid is ijepa_cifar10_depth=4_lr=0.001_s0: the config's run.name, the settings that vary and the
seed. Run the command again to go on after an interruption: it skips the finished runs and resumes a half-trained one.
A run that fails does not stop the ones after it, and the command then exits with status 1.
"""


def read_grid(path: pathlib.Path) -> tuple[str, dict[str, list[Any]], list[Any]]:
    """Returns the (config, settings, seeds) of a grid file.

    Raises:
        ValueError: if the file is not of the form GRID_HELP shows, or a list in it is empty.
    """

    try:
        grid = yaml.load(path.read_text(), Loader)
    except yaml.YAMLError as error:
        raise ValueError(f"{path} is not valid YAML: {' '.join(str(error).split())}") from None
    if not isinstance(grid, dict):
        raise ValueError(f"{path} must hold a mapping with the keys {', '.join(GRID_KEYS)}.")
    for key in grid:
        if key not in GRID_KEYS:
            raise ValueError(f"Unknown grid key {key}. Keys at the top level: {', '.join(GRID_KEYS)}.")
    for key in ("config", "seeds"):
        if key not in grid:
            raise ValueError(f"Missing grid key {key}.")
    settings = grid.get("settings") or {}
    if not isinstance(settings, dict):
        raise ValueError("settings must map each config key to a list of values, e.g. model.depth: [4, 6].")

    for key, values in {**settings, "seeds": grid["seeds"]}.items():
        if isinstance(values, dict):
            raise ValueError(f"{key} is a section. Write its keys with dots, e.g. {key}.{next(iter(values), 'key')}.")
        if not isinstance(values, list):
            raise ValueError(f"{key} is {values!r} in the grid, but it takes a list of values, e.g. [{values}].")
        if not values:
            raise ValueError(f"{key} is an empty list in the grid, so there is nothing to run. Give it a value.")
    for key in map(str, settings):
        name, equals, value = key.partition("=")
        if equals:
            raise ValueError(f"{key} is not a config key. Write its values in a list, e.g. {name}: [{value}].")
    for key in SET_BY_SWEEP:
        if key in settings:
            raise ValueError(f"{key} cannot be in the grid's settings: a sweep sets it. List the seeds under seeds.")
    return str(grid["config"]), settings, grid["seeds"]


def _override(key: str, value: Any) -> str:
    """Returns the key=value argument that `load_config` reads back as value."""

    text = yaml.safe_dump(value, default_flow_style=True, width=math.inf, allow_unicode=True).removesuffix("...\n")
    return f"{key}={text.strip()}"


def _setting(config: dict[str, Any], key: str) -> Any:
    """Returns the value of the dotted key in config."""

    return functools.reduce(operator.getitem, key.split("."), config)


def _labels(base: dict[str, Any], key: str, values: list[Any], shown: str) -> list[str]:
    """Returns how a run name shows each value of key, once converted to the type it has in the config base.

    Raises:
        ValueError: if base does not take one of the values, or two of them would give one run name.
    """

    labels: list[str] = []
    for value in values:
        config = copy.deepcopy(base)
        apply_override(config, _override(key, value))
        setting = compared(key, _setting(config, key))
        text = json.dumps(setting, ensure_ascii=False).strip('[]"')
        label = re.sub(r"[^\w.+-]+", "-", text)
        # on macOS two names that differ only in case are one directory.
        if label.casefold() in map(str.casefold, labels):
            raise ValueError(f"{shown} has two values that would give the same run name, {label}: {values}.")
        labels.append(label)
    return labels


def _short(key: str, keys: list[str]) -> str:
    """Returns the last part of key, with as many of the parts before it as set it apart from the other keys."""

    parts = key.split(".")
    endings = (".".join(parts[start:]) for start in range(len(parts) - 1, 0, -1))
    return next((end for end in endings if sum(f".{other}".endswith(f".{end}") for other in keys) == 1), key)


def expand(config: str, settings: dict[str, list[Any]], seeds: list[Any]) -> dict[str, list[str]]:
    """Returns {run name: the overrides that train it} for each combination of the settings and seeds.

    Every combination comes once with the first seed before any comes with the second. A name does not depend on the
    order of the keys or on which other values are listed, so a longer list keeps the runs already trained.

    Raises:
        FileNotFoundError: if there is no such config.
        ValueError: if the config does not have a key or take a value, or two runs would get the same name.
    """

    base = load_config(config)
    labels = {key: _labels(base, key, values, key) for key, values in settings.items()}
    seed_labels = _labels(base, "run.seed", seeds, "seeds")
    varying = sorted(key for key, values in settings.items() if len(values) > 1)

    runs = {}
    for seed, seed_label in zip(seeds, seed_labels, strict=True):
        for chosen in itertools.product(*(range(len(values)) for values in settings.values())):
            index = dict(zip(settings, chosen, strict=True))
            shown = [f"{_short(key, varying)}={labels[key][index[key]]}" for key in varying]
            name = "_".join([base["run"]["name"], *shown, f"s{seed_label}"])
            runs[name] = [
                *(_override(key, values[index[key]]) for key, values in settings.items()),
                _override("run.seed", seed),
                _override("run.name", name),
                "run.resume=true",
            ]
    return runs


def _run_config(base: str, overrides: list[str], keys: Iterable[str], elsewhere: bool) -> dict[str, Any]:
    """Returns the config that training base with overrides uses, as `training.read_config` does.

    Args:
        keys: the settings of the grid, which the run must train with as the overrides give them.
        elsewhere: whether another machine trains the run, and checks its own device, data and run directory.

    Raises:
        OSError, ValueError, RuntimeError: as `training.read_config`; also ValueError if the config's method replaces
            the value of one of the keys, as one that takes it from a checkpoint does.
    """

    asked = load_config(base, overrides)
    if elsewhere:
        config = copy.deepcopy(asked)
        variants.method(config).resolve(config)
        components.check(config, overrides)
        run.check_seed(config["run"]["seed"])
    else:
        config = training.read_config(base, overrides)
    for key in keys:
        value, used = _setting(asked, key), _setting(config, key)
        if used != value:
            raise ValueError(
                f"{key} is {value!r} in the grid, but {config['variant']} replaces it with {used!r}, so the run would "
                f"not be what the grid says. Take {key} out of the grid."
            )
    return config


def _train(command: list[str]) -> int:
    """Returns the exit status of command. A Ctrl-C kills it, without a traceback of its own."""

    handler = signal.signal(signal.SIGINT, signal.SIG_IGN)  # the process inherits this
    try:
        process = subprocess.Popen(command)
    finally:
        signal.signal(signal.SIGINT, handler)
    try:
        return process.wait()
    except KeyboardInterrupt:
        process.kill()
        process.wait()
        raise


def main() -> None:
    """Trains the runs of a grid file that have not finished, or prints the command that trains each run."""

    parser = argparse.ArgumentParser(
        description="Trains every combination of a grid of settings and seeds, one run after another.",
        epilog=GRID_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("grid", type=pathlib.Path, help="a YAML grid file, as below")
    parser.add_argument(
        "--print",
        action="store_true",
        help="print the train command of every run, one per line, instead of training, to share them between machines; "
        "a checkpoint the config takes settings from must be on this one",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="jepa-playground-sweep-") as directory:
        try:
            config, settings, seeds = read_grid(args.grid)
            load_config(config)  # so that an error names the file, not the copy
            # every run reads this copy, so an edit of the file while the sweep runs does not reach the later ones.
            base = shutil.copy(config_file(config), directory)
            runs = expand(base, settings, seeds)
            configs = {name: _run_config(base, overrides, settings, args.print) for name, overrides in runs.items()}
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))

        if args.print:
            for overrides in runs.values():
                print(shlex.join(["jepa-playground", "train", config, *overrides]))
            return

        finished, failed = 0, []
        for number, (name, overrides) in enumerate(runs.items(), 1):
            title = f"[{number}/{len(runs)}] {name}"
            if training.finished(configs[name]):
                print(f"{title} has finished, skipped", flush=True)
                finished += 1
                continue
            print(title, flush=True)
            # a process of its own, so that a run out of memory or killed does not take the sweep with it. -P keeps a
            # checkout in the working directory from being imported in place of the installed package.
            command = [sys.executable, "-P", "-m", "jepa_playground.cli", "train", base, *overrides]
            try:
                status = _train(command)
            except KeyboardInterrupt:
                print(f"{title} was interrupted. Run the same command again to go on from there.", flush=True)
                sys.exit(130)
            if status != 0:
                print(f"{title} failed", flush=True)
                failed.append(name)

    trained = len(runs) - finished - len(failed)
    print(f"{len(runs)} runs: {trained} trained, {finished} skipped, {len(failed)} failed", flush=True)
    if failed:
        sys.exit(f"{parser.prog}: these runs failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
