"""A table of result files, averaged over the runs that differ only by seed, with a column per setting that differs.

Usage:
    jepa-playground results runs/
    jepa-playground results runs/*/snapshots
    jepa-playground results --paired runs/a/result-plan.json runs/b/result-plan.json

The second reads the results of snapshots, which eval writes with checkpoint=, and has a row per training step: the mean
over the seeds measured at that step, with n saying how many. Without max_steps there is a row per epoch instead, at the
mean step of its seeds. The result of a finished run given with them is in a row of its own, marked (final).

The third compares two planning results from the same starts, episode by episode, in place of the table.
"""

import argparse
import collections
import itertools
import json
import math
import os
import pathlib
import re
import statistics
from collections.abc import Collection
from typing import Any

from jepa_playground import run
from jepa_playground.config import RESUME_MAY_CHANGE, experiment_settings, flatten
from jepa_playground.eval.world import wilson
from jepa_playground.sweep import short_key

# two-sided 95% Student t critical values for 1 to 30 degrees of freedom; 1.96 beyond.
T_95 = (
    *(12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228),
    *(2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086),
    *(2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042),
)
BENCHMARKS = ("bench", "bench-env")
METRIC_COLUMNS = ("kind", "metric", "n", "mean", "std", "low", "high")
# what a result says of the checkpoint, or of the phase, it was measured on, and the columns that show it.
CHECKPOINT_KEYS = {"snapshot", "checkpoint_epoch", "checkpoint_step", "checkpoint_phase", "phase"}
STEP_COLUMNS = ("phase", "step")
# the machine and the logging of a run, which a resume may change. If they differ, the lines under the table say so.
WITHOUT_COLUMN = RESUME_MAY_CHANGE - {"data.data_dir"}
# what two planning results must share to be compared episode by episode; the model and the planner may differ.
PAIRED_SETTINGS = ("env", "goal_offset_steps", "eval_budget")


def _load(file: pathlib.Path) -> dict[str, Any]:
    """Returns the result in file, refused as `load_results` says."""

    result = json.loads(file.read_text())
    if not isinstance(result, dict) or result.get("schema") != run.SCHEMA:
        raise ValueError(f"{file} is not a {run.SCHEMA} result file.")
    wrong = [name for name, value in result["metrics"].items() if not isinstance(value, int | float)]
    if wrong:
        raise ValueError(f"{file} has a metric that is not a number: {', '.join(wrong)}.")
    return result


def load_results(paths: list[pathlib.Path]) -> list[dict[str, Any]]:
    """Returns the results in paths: a result file, a run directory, or a directory of run directories.

    Raises:
        ValueError: if a file is not in the result schema or has a metric that is not a number.
    """

    files = []
    for path in paths:
        if path.is_dir():
            # a directory with no result of its own is read as the folder that holds the runs, as `view` takes it.
            files += sorted(path.glob("result-*.json")) or sorted(path.glob("*/result-*.json"))
        else:
            files.append(path)
    return [_load(file) for file in files]


def _runs_without_results(paths: list[pathlib.Path]) -> list[pathlib.Path]:
    """Returns the run directories in paths that hold no result file, of a snapshot or otherwise."""

    directories = [directory for path in paths if path.is_dir() for directory in (path, *sorted(path.iterdir()))]
    return [
        directory
        for directory in dict.fromkeys(directories)
        if (directory / "config.yaml").is_file()
        and not any(directory.glob("result-*.json"))
        and not any(directory.glob("snapshots/*/result-*.json"))
    ]


def _snapshot_note(paths: list[pathlib.Path]) -> str:
    """Returns a line that names the folders of snapshot results that the run directories in paths have, or "".

    A folder that is in paths itself is left out.
    """

    files = [file for path in paths for part in ("", "*/") for file in path.glob(f"{part}snapshots/*/result-*.json")]
    folders = ", ".join(sorted(map(str, {file.parents[1] for file in files} - set(paths))))
    return f"Results of snapshots are not in the table of a run. To see them, give: {folders}." if folders else ""


def _settings(result: dict[str, Any]) -> dict[str, Any]:
    """Returns the config settings the seeds of one experiment share, by dotted key."""

    return experiment_settings(result["config"])


def _conditions(result: dict[str, Any]) -> dict[str, Any]:
    """Returns what else the seeds share: how the run was evaluated and, for a benchmark, what was timed on what."""

    if result["kind"] not in BENCHMARKS:
        # a method of your own may hold out other data for each seed, so the same epochs take another number of steps.
        unshared = "checkpoint_epoch" if _has_max_steps(result) else "checkpoint_step"
        return {name: value for name, value in result["data"].items() if name != unshared}
    config, meta = flatten(result["config"]), result["meta"]
    return {
        **result["data"],
        **{name: meta.get(name) for name in ("phase", "device", "device_name")},
        # the disk the data was read from, and what the share of training that logging takes depends on.
        **{
            key: config.get(key)
            for key in ("data.data_dir", "logging.diagnostics", "logging.diagnostics_every", "logging.log_every")
        },
    }


def _group(results: list[dict[str, Any]], without: Collection[str] = ()) -> list[list[dict[str, Any]]]:
    """Groups the results that are seeds of one experiment, in the order they come.

    Args:
        without: the names in a result's conditions that do not tell two groups apart.
    """

    groups: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        # as JSON, because Python takes 1, 1.0 and True for equal.
        conditions = {key: value for key, value in _conditions(result).items() if key not in without}
        key = json.dumps([result["kind"], _settings(result), conditions], sort_keys=True)
        groups.setdefault(key, []).append(result)
    return list(groups.values())


def aggregate(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Groups the results that are seeds of one experiment and averages each metric.

    Returns:
        One row per group and metric: {"name", "kind", "metric", "n", "mean", "std", "low", "high", "episodes"}. n
        counts the results that record the metric and std is their sample standard deviation, None for n = 1. For
        several seeds, low and high are the 95% Student t interval of the mean and episodes is None. For the
        success_rate and success_rate_unsolved of one run of plan, they are the 95% Wilson interval of the rate and
        episodes is the number of episodes it is taken over. For any other metric of one run, all three are None.
    """

    return [row for group in _group(results) for row in _average(group)]


def _name(group: list[dict[str, Any]]) -> str:
    """Returns the whole words the run names of a group share."""

    names = [result["config"].get("run", {}).get("name", "") for result in group]
    prefix = os.path.commonprefix(names)
    if prefix not in names:
        prefix = re.sub(r"[^_.-]+$", "", prefix) or prefix
    return prefix.rstrip("_-.") or names[0]


def _outcomes(result: dict[str, Any], metric: str) -> list[bool]:
    """Returns whether each episode that metric is the success rate of succeeded, or [] for any other metric."""

    episodes = result.get("episodes", [])
    return {
        "success_rate": [episode["success"] for episode in episodes],
        "success_rate_unsolved": [episode["success"] for episode in episodes if not episode["solved_at_start"]],
    }.get(metric, [])


def _average(group: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Returns the rows of `aggregate` for one group."""

    rows = []
    for metric in dict.fromkeys(metric for result in group for metric in result["metrics"]):
        found = [result for result in group if metric in result["metrics"]]
        values = [result["metrics"][metric] for result in found]
        n, mean = len(values), statistics.fmean(values)
        std = low = high = episodes = None
        if n > 1:
            std = statistics.stdev(values)
            half = (T_95[n - 2] if n <= len(T_95) + 1 else 1.96) * std / n**0.5
            low, high = mean - half, mean + half
        elif outcomes := _outcomes(found[0], metric):
            episodes = len(outcomes)
            low, high = wilson(sum(outcomes), episodes)
        rows.append(
            {
                "name": _name(group),
                "kind": group[0]["kind"],
                "metric": metric,
                "n": n,
                "mean": mean,
                "std": std,
                "low": low,
                "high": high,
                "episodes": episodes,
            }
        )
    return rows


def _checkpoint(result: dict[str, Any]) -> tuple[str | None, int | None, bool]:
    """Returns the phase and step of the checkpoint a result was measured on, and whether it is a finished run's."""

    data, phases = result["data"], list(result["config"].get("phases") or [None])
    # a benchmark has the phase it timed in its meta. The result of a finished run names none, and is of the last.
    phase = data.get("checkpoint_phase") or result.get("meta", {}).get("phase") or phases[-1]
    return phase, data.get("checkpoint_step"), not data.get("snapshot")


def _has_max_steps(result: dict[str, Any]) -> bool:
    """Returns whether the phase a result was measured in sets max_steps, and so not only its epochs."""

    config, (phase, *_) = result["config"], _checkpoint(result)
    section = (config.get("phases") or {}).get(phase) or config.get("optimization") or {}
    return section.get("max_steps") is not None


def by_step(group: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Averages the seeds of one experiment at each step they were measured at or, without max_steps, at each epoch.

    Args:
        group: results of one kind that differ only by seed and checkpoint.

    Returns:
        The rows of `aggregate`, each with "phase", "step", the mean over the seeds of an epoch, and "final", which
        says that it is of the finished run and not of a snapshot. They are listed by metric, then in the order of
        training.
    """

    phases = list(group[0]["config"].get("phases") or [None])

    def position(checkpoint: tuple[str | None, int | None, bool]) -> tuple[int, int, bool]:
        phase, reached, final = checkpoint
        return phases.index(phase), -1 if reached is None else reached, final

    found: dict[tuple[str | None, int | None, bool], list[dict[str, Any]]] = {}
    for result in group:
        phase, step, final = _checkpoint(result)
        reached = step if _has_max_steps(result) else result["data"].get("checkpoint_epoch", step)
        found.setdefault((phase, reached, final), []).append(result)
    rows = []
    for phase, reached, final in sorted(found, key=position):
        seeds = found[phase, reached, final]
        steps = [step for _, step, _ in map(_checkpoint, seeds) if step is not None]
        step = round(statistics.fmean(steps)) if steps else None
        rows += [{**row, "name": _name(group), "phase": phase, "step": step, "final": final} for row in _average(seeds)]
    metrics = list(dict.fromkeys(row["metric"] for row in rows))
    return sorted(rows, key=lambda row: metrics.index(row["metric"]))


def curves(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Returns each metric of snapshots against step, averaged over the seeds as `by_step` does, for the viewer.

    Returns:
        One dict per experiment, kind of result, evaluation settings, metric and phase: {"kind", "data", "metric",
        "phase", "steps", "values", "std", "n"}. "data" holds the settings, "std" and "n" are those of `aggregate` at
        each step, and a metric that is not a finite number is left out.
    """

    def drawn(metrics: dict[str, Any]) -> dict[str, float]:
        return {name: x for name, x in metrics.items() if isinstance(x, int | float) and math.isfinite(x)}

    results = [{**result, "metrics": drawn(result["metrics"])} for result in results]
    found = []
    for group in _group(results, CHECKPOINT_KEYS):
        data = {key: value for key, value in sorted(_conditions(group[0]).items()) if key not in CHECKPOINT_KEYS}
        for (metric, phase), rows in itertools.groupby(by_step(group), lambda row: (row["metric"], row["phase"])):
            points = list(rows)
            curve = {"kind": group[0]["kind"], "data": data, "metric": metric, "phase": phase}
            columns = {"steps": "step", "values": "mean", "std": "std", "n": "n"}
            found.append(curve | {name: [row[key] for row in points] for name, key in columns.items()})
    return found


def _values(key: str, found: list[dict[str, Any]]) -> set[str | None]:
    """Returns the distinct values of key as JSON, with None for a dict that does not have it."""

    return {json.dumps(flat[key]) if key in flat else None for flat in found}


def _differing(found: list[dict[str, Any]]) -> list[str]:
    """Returns the keys whose value is not the same in every dict, sorted."""

    return [key for key in sorted(set().union(*found)) if len(_values(key, found)) > 1]


def _setting_columns(settings: list[dict[str, Any]]) -> list[str]:
    """Returns the settings that get a column: `variant` first, if it differs, then what differs within a method.

    What differs only from one method to another, often most of the config, is left to the variant column.
    """

    methods: dict[str | None, list[dict[str, Any]]] = {}
    for flat in settings:
        methods.setdefault(flat.get("variant"), []).append(flat)
    within = {key for method in methods.values() for key in _differing(method)}
    return [*(["variant"] if len(methods) > 1 else []), *sorted(within - WITHOUT_COLUMN)]


def _sort_key(value: Any) -> tuple[int, Any]:
    """Returns a key that sorts settings of any type: null, booleans, numbers by size, strings, then lists."""

    if value is None:
        return 0, 0
    if isinstance(value, bool):
        return 1, value
    if isinstance(value, int | float):
        return 2, value
    if isinstance(value, str):
        return 3, value
    if isinstance(value, list):
        return 4, [_sort_key(item) for item in value]
    return 5, json.dumps(value)


def _text(value: Any) -> str:
    """Returns a setting as the table shows it, with a string in quotes if it would read as another type."""

    text = json.dumps(value, ensure_ascii=False)
    if not isinstance(value, str) or not value.strip() or value == "-":
        return text
    try:
        json.loads(value)
    except ValueError:
        return value
    return text


def _cell(settings: dict[str, Any], key: str) -> str:
    """Returns the text of the setting key, or a dash for a config that does not have it."""

    return _text(settings[key]) if key in settings else "-"


def _align(lines: list[list[str]]) -> str:
    """Returns lines of cells as text in aligned columns."""

    widths = [max(map(len, column)) for column in zip(*lines, strict=True)]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip() for line in lines
    )


def table(results: list[dict[str, Any]]) -> str:
    """Returns the averaged results as text: a column per setting that differs, then the metrics.

    The run names are shown only when the settings do not tell the rows apart. The lines under the table name what
    else differs between its rows, since that may explain a difference as well as the settings do.

    If any of the results is of a snapshot, there is a row for each step or epoch, in the order of training.
    """

    stepped = any(result["data"].get("snapshot") for result in results)
    groups = _group(results, CHECKPOINT_KEYS if stepped else ())
    columns = _setting_columns([_settings(group[0]) for group in groups])

    def position(group: list[dict[str, Any]]) -> list[tuple[bool, Any]]:
        settings = _settings(group[0])
        return [(key in settings, _sort_key(settings.get(key))) for key in columns]

    groups.sort(key=position)
    alike: dict[tuple[str, ...], list[list[dict[str, Any]]]] = {}
    for group in groups:
        settings = _settings(group[0])
        alike.setdefault((group[0]["kind"], *(_cell(settings, key) for key in columns)), []).append(group)
    named = not columns or any(len(same) > 1 for same in alike.values())

    keys = {key for result in results for key in flatten(result["config"])}
    phased = any(_checkpoint(result)[0] for result in results)
    shown = STEP_COLUMNS[0 if phased else 1 :] if stepped else ()
    header = [short_key(key, {*keys, "run", *METRIC_COLUMNS, *shown}) for key in columns]
    lines = [[*(["run"] if named else []), *header, *METRIC_COLUMNS[:2], *shown, *METRIC_COLUMNS[2:]]]
    notes: list[str] = []
    for (_, *cells), same in alike.items():
        for row in (row for group in same for row in (by_step(group) if stepped else _average(group))):
            numbers = ("-" if row[name] is None else f"{row[name]:.4g}" for name in ("mean", "std", "low", "high"))
            name = [row["name"]] if named else []
            at = [_step_cell(row, column) for column in shown]
            lines.append([*name, *cells, row["kind"], row["metric"], *at, str(row["n"]), *numbers])
            if row["episodes"] is not None:
                notes = [
                    "The interval of a row with n = 1 covers the episodes drawn, not another training seed or another "
                    "draw of the planner's noise."
                ]
    notes += _notes(list(alike.values()), columns, CHECKPOINT_KEYS if stepped else ())
    return "\n\n".join([_align(lines), *notes])


def _step_cell(row: dict[str, Any], column: str) -> str:
    """Returns the text of one of STEP_COLUMNS for a row of `by_step`."""

    if row[column] is None:
        return "-"
    return f"{row[column]} (final)" if column == "step" and row["final"] else str(row[column])


def _notes(alike: list[list[list[dict[str, Any]]]], columns: list[str], without: Collection[str]) -> list[str]:
    """Returns what the table has to say about differences that have no column and about the seeds in a row.

    Args:
        alike: the groups, listed together where they share a kind and the value of every column.
        without: the names in a result's conditions that the groups were made without.
    """

    groups = [same[0] for same in alike]  # the others of same are told apart below
    settings = [_settings(group[0]) for group in groups]
    # a setting that only one method has is part of that method, so it is not worth a mention.
    others = [key for key in _differing(settings) if key not in columns and len(_values(key, settings) - {None}) > 1]
    for kind in dict.fromkeys(group[0]["kind"] for group in groups):
        conditions = [_conditions(group[0]) for group in groups if group[0]["kind"] == kind]
        others += [key for key in _differing(conditions) if key not in {*columns, *without}]
    notes = [f"Also different between rows: {', '.join(dict.fromkeys(others))}."] if others else []

    apart = []
    for same in alike:
        if len(same) == 1:
            continue
        found = [{**_settings(group[0]), **_conditions(group[0])} for group in same]
        cells = [[f"{key}={_cell(flat, key)}" for key in _differing(found) if key not in without] for flat in found]
        apart.append(_align([[_name(group), *line] for group, line in zip(same, cells, strict=True)]))
    if apart:
        heading = "Rows with the same settings that were not averaged, and what differs:"
        notes.append("\n".join([heading, *dict.fromkeys(apart)]))

    doubled: dict[str, None] = {}
    for group in (group for same in alike for group in same if group[0]["kind"] not in BENCHMARKS):
        names: dict[tuple[Any, ...], list[str]] = {}
        for result in group:
            names.setdefault((result["config"]["run"]["seed"], *_checkpoint(result)), []).append(_name([result]))
        doubled |= {f"seed {seed} ({', '.join(runs)})": None for (seed, *_), runs in names.items() if len(runs) > 1}
    if doubled:
        notes.append(f"Counted more than once in n: {', '.join(doubled)}.")

    ranges = []
    for group in (group for same in alike for group in same if not without):
        for unit in ("step", "epoch"):
            ends = [result["data"].get(f"checkpoint_{unit}") or 0 for result in group]
            if min(ends) < max(ends):
                ranges.append(f"Final {unit} differs within a row: {min(ends)} to {max(ends)} ({_name(group)}).")
    return [*notes, "\n".join(ranges)] if ranges else notes


def paired(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, float]:
    """Compares two planning results on the same starts, by the episodes that only one of them solves.

    The p value is that of the two-sided exact McNemar test. The interval is method 10 of "Improved confidence intervals
    for the difference between binomial proportions based on paired data" (Newcombe, 1998).

    Both take the trained models and the planner's noise as given, so a small p does not say that one recipe beats the
    other: another training seed or another draw of the noise can turn it around. A large p may only mean that few
    episodes tell the two apart.

    Args:
        a: the "episodes" of one result.
        b: those of the other, in the same order.

    Returns:
        {"rate_a", "rate_b", "difference", "low", "high", "only_a", "only_b", "n", "p"}. difference is rate_a - rate_b,
        low and high are the ends of its 95% interval, and only_a and only_b count the episodes solved by one alone.
    """

    n = len(a)
    counts = collections.Counter((one["success"], other["success"]) for one, other in zip(a, b, strict=True))
    both, only_a, only_b, neither = (counts[x, y] for x, y in itertools.product((True, False), repeat=2))
    solved_a, solved_b = both + only_a, both + only_b
    rate_a, rate_b, difference = solved_a / n, solved_b / n, (only_a - only_b) / n
    (low_a, high_a), (low_b, high_b) = wilson(solved_a, n), wilson(solved_b, n)

    # the correlation of the two outcomes, with the paper's continuity correction where it is positive.
    covariance: float = both * neither - only_a * only_b
    if covariance > 0:
        covariance = max(covariance - n / 2, 0)
    scale = math.sqrt(solved_a * (n - solved_a) * solved_b * (n - solved_b))
    phi = covariance / scale if scale else 0.0

    def combined(x: float, y: float) -> float:
        return math.sqrt(x**2 - 2 * phi * x * y + y**2)

    alone = only_a + only_b
    tail = sum(math.comb(alone, k) for k in range(min(only_a, only_b) + 1)) / 2**alone
    return {
        "rate_a": rate_a,
        "rate_b": rate_b,
        "difference": difference,
        "low": difference - combined(rate_a - low_a, high_b - rate_b),
        "high": difference + combined(high_a - rate_a, rate_b - low_b),
        "only_a": only_a,
        "only_b": only_b,
        "n": n,
        "p": min(1.0, 2 * tail),
    }


def _paired_text(files: list[pathlib.Path]) -> str:
    """Returns what `paired` finds for two result files of plan, as text.

    Raises:
        ValueError: if a file lists no episodes, or the two differ in their starts or in PAIRED_SETTINGS.
    """

    results = [_load(file) for file in files]
    for file, result in zip(files, results, strict=True):
        if not result.get("episodes"):
            raise ValueError(f"{file} lists no planned episodes. `eval <run> plan` writes a result that does.")
    first, second = (result["data"] for result in results)
    differing = [key for key in PAIRED_SETTINGS if first[key] != second[key]]
    if differing:
        values = ", ".join(f"{key} ({first[key]} and {second[key]})" for key in differing)
        raise ValueError(f"the two results cannot be paired, because they differ in {values}.")

    def start(episode: dict[str, Any]) -> tuple[int, int]:
        return episode["episode"], episode["step"]

    a, b = (sorted(result["episodes"], key=start) for result in results)
    if list(map(start, a)) != list(map(start, b)):
        raise ValueError(
            "the two results cannot be paired, because their episodes start from different places. They were probably "
            "planned with a different `episodes` or `seed`, or on different held-out data."
        )

    found = paired(a, b)
    lines = [["", "result", "success_rate", "solved alone"]]
    for name, file in zip("ab", files, strict=True):
        lines.append([name, str(file), f"{found[f'rate_{name}']:.4g}", str(found[f"only_{name}"])])
    return "\n\n".join(
        [
            _align(lines),
            f"a - b: {found['difference']:.4g} (95% interval {found['low']:.4g} to {found['high']:.4g})\n"
            f"p = {found['p']:.4g} (exact McNemar test, {found['n']} episodes)",
            "This compares the two results on these starts, with one draw of the planner's noise, since `seed` sets "
            "both.\nTo compare two recipes, train several seeds of each and read the table that results prints without "
            "--paired.",
        ]
    )


def main() -> None:
    """Prints the table of the result files in the given run directories, or the comparison of two of them."""

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    given = parser.add_mutually_exclusive_group(required=True)
    given.add_argument(
        "paths",
        nargs="*",
        default=[],
        type=pathlib.Path,
        help="run directories, the directory that holds them, or result files, e.g. runs/; for the results at each "
        "step, the snapshots folders of runs, e.g. runs/*/snapshots",
    )
    given.add_argument(
        "--paired",
        nargs=2,
        type=pathlib.Path,
        metavar=("a", "b"),
        help="two result files of plan with the same starts, to compare episode by episode",
    )
    args = parser.parse_args()

    try:
        if args.paired:
            print(_paired_text(args.paired))
            return
        results = load_results(args.paths)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    note = _snapshot_note(args.paths)
    if not results:
        parser.error(f"no result-*.json files found. {note}".rstrip())
    print(table(results))
    if note:
        print(f"\n{note}")
    missing = _runs_without_results(args.paths)
    if missing:
        print(f"\nNo results yet: {', '.join(map(str, missing))}.")


if __name__ == "__main__":
    main()
