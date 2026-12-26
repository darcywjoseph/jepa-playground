"""Train and evaluate every combination of a grid of settings and seeds, one run after another."""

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
from typing import Any, NamedTuple, NoReturn

import torch
import yaml

from jepa_playground import components, envs, run, runtime, training
from jepa_playground.config import (
    Loader,
    apply_override,
    compared,
    config_file,
    experiment_settings,
    flatten,
    load_config,
    sweep_files,
)
from jepa_playground.eval import __main__ as eval_cli

GRID_KEYS = ("config", "settings", "seeds", "eval")
SET_BY_SWEEP = ("run.name", "run.seed", "run.resume")

EXAMPLE = "ijepa/sweeps/cifar10_lr_regularizer"
COPY_EXAMPLE = f"jepa-playground config {EXAMPLE} > grid.yaml"

GRID_HELP = """\
{example} is an example grid to run as it is or copy and edit:

  {copy}

{grid}
config is a YAML config file or the name of a shipped config. settings, which may be left out, gives a list of values
for each config key. A run is named after the config's run.name, the settings that vary and the seed, such as
ijepa_cifar10_regularizer=none_lr=0.001_s0. eval, which may be left out too, lists the evaluations of every run, each
written as after `jepa-playground eval <run>`, such as plan episodes=50 or probe=knn checkpoint=all.

Run the command again to go on after an interruption: it skips the finished runs, resumes a half-trained one and
evaluates a trained one that lacks a result. A run or an evaluation that fails does not stop the ones after it, and the
command then exits with status 1.
"""


class Evaluation(NamedTuple):
    """An evaluation of the grid."""

    text: str  # as the grid has it
    words: list[str]  # what follows the run directory on the command line
    task: list[str]  # the task and its overrides
    chosen: dict[str, str]  # checkpoint= and phase=
    device: str


class _EvalParser(argparse.ArgumentParser):
    """Refuses the arguments with a ValueError, because the mistake is in the grid and not on the command line."""

    def error(self, message: str) -> NoReturn:
        raise ValueError(message)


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


def _read_eval(arguments: list[str]) -> tuple[list[str], dict[str, str], str]:
    """Returns the (task, chosen, device) of the eval command's arguments, or raises ValueError if it refuses them."""

    parser = _EvalParser(add_help=False)
    eval_cli.add_arguments(parser)
    args = parser.parse_intermixed_args(arguments)
    return *eval_cli.read_task(args.task), args.device


def read_grid(path: pathlib.Path) -> tuple[str, dict[str, list[Any]], list[Any], list[Evaluation]]:
    """Returns the (config, settings, seeds, evaluations) of a grid file.

    Raises:
        ValueError: if the file does not hold a grid, a list of settings or seeds in it is empty, or the eval command
            does not take an evaluation in it.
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

    listed = grid.get("eval") or []
    if not isinstance(listed, list) or not all(isinstance(text, str) for text in listed):
        raise ValueError(
            f"eval is {listed!r} in the grid, but it takes a list of what to write after `jepa-playground eval <run>`, "
            "e.g. a line with - probe=knn,linear."
        )
    evaluations = []
    for text in listed:
        try:
            words = shlex.split(text)
            evaluations.append(Evaluation(text, words, *_read_eval(["run", *words])))
        except ValueError as error:
            raise _refused(text, error) from None
    return str(grid["config"]), settings, grid["seeds"], evaluations


def _refused(text: str, reason: object) -> ValueError:
    """Returns the error for an evaluation of the grid that cannot be run."""

    return ValueError(f"eval has {text!r} in the grid, which cannot be run: {reason}")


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

    A name does not depend on the order of the keys, and shows only the settings that have two or more values. A grid
    keeps the runs already trained when it gains a seed or a third value for a setting. A second value for a setting
    renames them, and they are trained again.

    Raises:
        FileNotFoundError: if there is no such config.
        ValueError: if the config does not have a key or take a value, or two runs would get the same name.
    """

    base = load_config(config)
    labels = {key: _labels(base, key, values, key) for key, values in settings.items()}
    seed_labels = _labels(base, "run.seed", seeds, "seeds")
    keys = {**flatten(base), **settings}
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
        training.resolve(config)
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


def _check_evaluations(evaluations: list[Evaluation], config: dict[str, Any], elsewhere: bool) -> None:
    """Raises ValueError unless each evaluation fits a run of config and leaves the results of the others alone.

    Args:
        elsewhere: whether another machine evaluates the run, so its device and environment go unchecked.
    """

    writers: dict[str, list[tuple[Evaluation, dict[str, Any]]]] = {}
    for evaluation in evaluations:
        try:
            results = eval_cli.result_settings(config, evaluation.task)
            _check_checkpoint(evaluation, config)
            if not elsewhere:
                runtime.pick_device(evaluation.device)
                if evaluation.task[0] == "plan":
                    for settings in results.values():
                        envs.make(settings["env"], 1).close()
        except (ImportError, RuntimeError, ValueError) as error:  # ImportError: an extra is not installed
            raise _refused(evaluation.text, error) from None
        for kind, settings in results.items():
            for other, other_settings in writers.get(kind, []):
                same = (settings, evaluation.device) == (other_settings, other.device)
                if not same and _share_a_checkpoint(evaluation, other):
                    raise _refused(evaluation.text, f"its {kind} result would replace the one of {other.text!r}.")
            writers.setdefault(kind, []).append((evaluation, settings))


def _check_checkpoint(evaluation: Evaluation, config: dict[str, Any]) -> None:
    """Raises ValueError if a run of config cannot save the checkpoints the evaluation chooses."""

    checkpoint, phase = evaluation.chosen.get("checkpoint"), evaluation.chosen.get("phase")
    if checkpoint is None:
        eval_cli.chosen_checkpoints(run.run_dir(config), checkpoint, phase)  # refuses a phase
        return
    if not eval_cli.names_checkpoint(checkpoint):
        raise ValueError(f"checkpoint is {checkpoint!r}; give a step or all.")
    if config.get("logging", {}).get("snapshot_every") is None:
        raise ValueError("the runs keep no snapshots. Add logging.snapshot_every: [1] to the settings.")
    phases = config.get("phases", {})
    if phase is not None and phase not in phases:
        raise ValueError(f"phase is {phase!r}, and the phases of the config are: {', '.join(phases) or 'none'}.")
    sections = [phases[phase]] if phase is not None else list(phases.values()) or [config["optimization"]]
    limits = [section["max_steps"] for section in sections]
    if checkpoint != "all" and None not in limits and int(checkpoint) > max(limits):
        raise ValueError(f"checkpoint is {checkpoint}, but max_steps stops the runs at step {max(limits)}.")


def _share_a_checkpoint(one: Evaluation, other: Evaluation) -> bool:
    """Returns whether two evaluations may be of one checkpoint."""

    steps, phases = ([each.chosen.get(key) for each in (one, other)] for key in ("checkpoint", "phase"))
    steps = [step and step.lstrip("0") for step in steps]  # 08 is step 8
    same_step = steps[0] == steps[1] or (None not in steps and "all" in steps)
    return same_step and (phases[0] == phases[1] or None in phases)


def _evaluated(config: dict[str, Any], evaluation: Evaluation) -> bool:
    """Returns whether config's run has every result of the evaluation, from the weights and settings it would use."""

    path = run.run_dir(config)
    try:
        names = eval_cli.chosen_checkpoints(path, evaluation.chosen.get("checkpoint"), evaluation.chosen.get("phase"))
    except (OSError, ValueError):
        return False  # the eval command says why
    for name in names:
        try:
            # so a result from before the run trained on does not count.
            at = eval_cli.measured_at(torch.load(path / name, map_location="cpu", mmap=True), name)
        except Exception:  # torch.load raises many kinds for a damaged file
            return False  # the eval command says why
        for kind, settings in eval_cli.result_settings(config, evaluation.task).items():
            file = run.evaluation_dir(path, name) / f"result-{kind}.json"
            try:
                result = json.loads(file.read_text())
                # a file copied here from another machine may be of a run with another config.
                if run.first_difference(config, result["config"]) is not None:
                    return False
                if not _is_result_of(result, {**settings, **at}, evaluation):
                    return False
            except (FileNotFoundError, KeyError, TypeError, ValueError):  # none, or not a whole result
                return False
    return True


def _is_result_of(result: dict[str, Any], settings: dict[str, Any], evaluation: Evaluation) -> bool:
    """Returns whether result was measured with settings, on the device the evaluation names if it names one.

    Raises:
        KeyError, TypeError, ValueError: if result is not one the eval command writes.
    """

    data, meta = result["data"], result["meta"]
    if evaluation.device not in ("auto", meta["device"]):
        return False
    for key, value in json.loads(json.dumps(settings)).items():
        if key not in data:
            return False
        if value is None and data[key] is not None:
            # a null that the evaluation filled in. Only its command line tells it from the same value given by hand.
            task, *_ = _read_eval(meta["argv"][1:])
            asked = eval_cli.result_settings(result["config"], task)[result["kind"]]
            if asked[key] is not None:
                return False
        elif data[key] != value:
            return False
    return True


def _other_data(config: dict[str, Any]) -> list[str]:
    """Returns the settings that gave the run of config other data to train on, as "key=old, not new"."""

    saved = yaml.safe_load((run.run_dir(config) / "config.yaml").read_text())
    had, asked = experiment_settings(saved), experiment_settings(config)
    keys = ("data.data_dir", "data.path")
    return [f"{key}={had.get(key)}, not {asked.get(key)}" for key in keys if had.get(key) != asked.get(key)]


def _run_command(command: list[str]) -> int:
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
    """Trains and evaluates the runs of a grid file that have not finished, or prints the commands that do."""

    example = textwrap.indent(sweep_files()[EXAMPLE].read_text(), "  ")
    parser = argparse.ArgumentParser(
        description="Trains and evaluates every combination of a grid of settings and seeds, one run after another.",
        epilog=GRID_HELP.format(example=EXAMPLE, copy=COPY_EXAMPLE, grid=example),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("grid", help=f"a YAML grid file, or the name of a shipped one, e.g. {EXAMPLE}")
    parser.add_argument(
        "--print",
        action="store_true",
        help="print the train and eval commands of every run, one run per line, instead of running them, to share the "
        "runs between machines; a checkpoint the config takes settings from must be on this one",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="jepa-playground-sweep-") as directory:
        try:
            config, settings, seeds, evaluations = read_grid(grid_file(args.grid))
            load_config(config)  # first, so an error names the file and not the copy below
            # a copy, so editing the config during the sweep does not change the later runs.
            base = shutil.copy(config_file(config), directory)
            runs = expand(base, settings, seeds)
            configs = {name: _run_config(base, overrides, settings, args.print) for name, overrides in runs.items()}
            for run_config in configs.values():
                _check_evaluations(evaluations, run_config, args.print)
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))

        def eval_arguments(name: str, evaluation: Evaluation) -> list[str]:
            return ["eval", str(run.run_dir(configs[name])), *evaluation.words]

        if args.print:
            for name, overrides in runs.items():
                commands = [["train", config, *overrides], *(eval_arguments(name, each) for each in evaluations)]
                print(" && ".join(shlex.join(["jepa-playground", *command]) for command in commands))
            return

        trained, evaluated, finished = 0, 0, 0
        failed: dict[str, list[str]] = {}
        for number, (name, overrides) in enumerate(runs.items(), 1):
            to_train = not training.finished(configs[name])
            for other in [] if to_train else _other_data(configs[name]):
                print(f"[{number}/{len(runs)}] {name} was trained with {other}", flush=True)
            # a result found before the training has ended is not of the final weights.
            missing = [each for each in evaluations if to_train or not _evaluated(configs[name], each)]
            if not to_train and not missing:
                print(f"[{number}/{len(runs)}] {name} has finished, skipped", flush=True)
                finished += 1
                continue
            steps = {name: ["train", base, *overrides]} if to_train else {}
            steps |= {f"{name} eval {each.text}".rstrip(): eval_arguments(name, each) for each in missing}
            for step, arguments in steps.items():
                title = f"[{number}/{len(runs)}] {step}"
                print(title, flush=True)
                # a new process, so a run that is killed or out of memory does not end the sweep. -P stops a checkout in
                # the working directory from shadowing the installed package.
                command = [sys.executable, "-P", "-m", "jepa_playground.cli", *arguments]
                try:
                    status = _run_command(command)
                except KeyboardInterrupt:
                    print(f"{title} was interrupted. Run the same command again to go on from there.", flush=True)
                    sys.exit(130)
                if status != 0:
                    print(f"{title} failed", flush=True)
                    failed.setdefault(name, []).append(step)
                    if arguments[0] == "train":
                        break
            if name not in failed:
                trained += to_train
                evaluated += not to_train

    done = f"{trained} trained and evaluated, {evaluated} evaluated" if evaluations else f"{trained} trained"
    print(f"{len(runs)} runs: {done}, {finished} skipped, {len(failed)} failed", flush=True)
    if failed:
        sys.exit(f"{parser.prog}: these runs failed: {', '.join(itertools.chain(*failed.values()))}")


if __name__ == "__main__":
    main()
