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
import textwrap
from collections.abc import Collection, Iterable
from typing import Any

import yaml

from jepa_playground import components, run, training, variants
from jepa_playground.config import Loader, apply_override, compared, config_file, flatten, load_config, sweep_files

GRID_KEYS = ("config", "settings", "seeds")
SET_BY_SWEEP = ("run.name", "run.seed", "run.resume")

EXAMPLE = "ijepa/sweeps/cifar10_lr_regularizer"
COPY_EXAMPLE = f"jepa-playground config {EXAMPLE} > grid.yaml"

GRID_HELP = """\
{example} is an example grid to run as it is or copy and edit:

  {copy}

{grid}
config is a YAML config file or the name of a shipped config. settings, which may be left out, gives a list of values
for each config key. A run is named after the config's run.name, the settings that vary and the seed, such as
ijepa_cifar10_regularizer=none_lr=0.001_s0.

Run the command again to go on after an interruption: it skips the finished runs and resumes a half-trained one.
A run that fails does not stop the ones after it, and the command then exits with status 1.
"""


def grid_file(path: str) -> pathlib.Path:
    """Returns the file at path, or the shipped grid path names when there is no such file.

    Raises:
        FileNotFoundError: if there is neither.
    """

    if pathlib.Path(path).is_file():
        return pathlib.Path(path)
    shipped = sweep_files().get(path)
    if shipped is None:
        raise FileNotFoundError(
            f"{path} is neither a file nor the name of a shipped grid. Copy the example to start one: `{COPY_EXAMPLE}`."
        )
    return shipped


def read_grid(path: pathlib.Path) -> tuple[str, dict[str, list[Any]], list[Any]]:
    """Returns the (config, settings, seeds) of a grid file.

    Raises:
        ValueError: if the file does not hold a grid, or a list in it is empty.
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
        # macOS ignores case in file names, so these two would share a run directory.
        if label.casefold() in map(str.casefold, labels):
            raise ValueError(f"{shown} has two values that would give the same run name, {label}: {values}.")
        labels.append(label)
    return labels


def short_key(key: str, keys: Collection[str]) -> str:
    """Returns the last part of key, with as many of the parts before it as set it apart from the other keys."""

    parts = key.split(".")
    endings = (".".join(parts[start:]) for start in range(len(parts) - 1, 0, -1))
    return next((end for end in endings if sum(f".{other}".endswith(f".{end}") for other in keys) == 1), key)


def expand(config: str, settings: dict[str, list[Any]], seeds: list[Any]) -> dict[str, list[str]]:
    """Returns {run name: the overrides that train it} for each combination of the settings and seeds.

    A name does not depend on the order of the keys or on the other values listed, so a grid can grow and keep the runs
    already trained.

    Raises:
        FileNotFoundError: if there is no such config.
        ValueError: if the config does not have a key or take a value, or two runs would get the same name.
    """

    base = load_config(config)
    labels = {key: _labels(base, key, values, key) for key, values in settings.items()}
    seed_labels = _labels(base, "run.seed", seeds, "seeds")
    keys = flatten(base)
    varying = sorted(key for key, values in settings.items() if len(values) > 1)

    runs = {}
    for seed, seed_label in zip(seeds, seed_labels, strict=True):
        for chosen in itertools.product(*(range(len(values)) for values in settings.values())):
            index = dict(zip(settings, chosen, strict=True))
            shown = [f"{short_key(key, keys)}={labels[key][index[key]]}" for key in varying]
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
        keys: the settings of the grid.
        elsewhere: whether another machine trains the run, so its device, data and run directory go unchecked.

    Raises:
        OSError, ValueError, RuntimeError: as `training.read_config`; also ValueError if the method replaces the
            value of one of the keys, as one that takes it from a checkpoint does.
    """

    asked = load_config(base, overrides)
    if elsewhere:
        config = copy.deepcopy(asked)
        variants.method(config).resolve(config)
        components.check(config, overrides)
        run.check_seed(config["run"]["seed"])
        training.check_logging(config)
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
    """Returns the exit status of command, which a Ctrl-C kills."""

    handler = signal.signal(signal.SIGINT, signal.SIG_IGN)  # inherited, so the child prints no traceback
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

    example = textwrap.indent(sweep_files()[EXAMPLE].read_text(), "  ")
    parser = argparse.ArgumentParser(
        description="Trains every combination of a grid of settings and seeds, one run after another.",
        epilog=GRID_HELP.format(example=EXAMPLE, copy=COPY_EXAMPLE, grid=example),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("grid", help=f"a YAML grid file, or the name of a shipped one, e.g. {EXAMPLE}")
    parser.add_argument(
        "--print",
        action="store_true",
        help="print the train command of every run, one per line, instead of training, to share them between machines; "
        "a checkpoint the config takes settings from must be on this one",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="jepa-playground-sweep-") as directory:
        try:
            config, settings, seeds = read_grid(grid_file(args.grid))
            load_config(config)  # first, so an error names the file and not the copy below
            # a copy, so editing the config during the sweep does not change the later runs.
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
            # a new process, so a run that is killed or out of memory does not end the sweep. -P stops a checkout in the
            # working directory from shadowing the installed package.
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
