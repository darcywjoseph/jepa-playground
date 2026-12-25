"""A table of result files, averaged over the runs that differ only by seed, with a column per setting that differs.

Usage: jepa-playground results runs/
"""

import argparse
import json
import os
import pathlib
import re
import statistics
from typing import Any

from jepa_playground import run
from jepa_playground.config import LOG_INTERVALS, experiment_settings, flatten
from jepa_playground.sweep import short_key

# two-sided 95% Student t critical values for 1 to 30 degrees of freedom; 1.96 beyond.
T_95 = (
    *(12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228),
    *(2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086),
    *(2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042),
)
METRIC_COLUMNS = ("kind", "metric", "n", "mean", "std", "±95%")
# the machine and the logging of a run. If they differ, the lines under the table say so.
WITHOUT_COLUMN = LOG_INTERVALS | {
    "runtime.device",
    "runtime.amp",
    "runtime.compile",
    "data.num_workers",
    "logging.media_every",
    "logging.snapshot_every",
}


def load_results(paths: list[pathlib.Path]) -> list[dict[str, Any]]:
    """Returns the results in paths: a result file, a run directory, or a directory of run directories.

    Raises:
        ValueError: if a file is not in the result schema.
    """

    files = []
    for path in paths:
        if path.is_dir():
            # a directory with no result of its own is read as the folder that holds the runs, as `view` takes it.
            files += sorted(path.glob("result-*.json")) or sorted(path.glob("*/result-*.json"))
        else:
            files.append(path)
    results = []
    for file in files:
        result = json.loads(file.read_text())
        if not isinstance(result, dict) or result.get("schema") != run.SCHEMA:
            raise ValueError(f"{file} is not a {run.SCHEMA} result file.")
        results.append(result)
    return results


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
    """Returns a line that says which run directories in paths have results of snapshots, or "" if none has."""

    files = [file for path in paths for part in ("", "*/") for file in path.glob(f"{part}snapshots/*/result-*.json")]
    folders = ", ".join(sorted({str(file.parents[1]) for file in files}))
    return f"Results of snapshots are not in the table of a run. To see them, give: {folders}." if folders else ""


def _settings(result: dict[str, Any]) -> dict[str, Any]:
    """Returns the config settings the seeds of one experiment share, by dotted key."""

    return flatten(experiment_settings(result["config"]))


def _conditions(result: dict[str, Any]) -> dict[str, Any]:
    """Returns what else the seeds share: how the run was evaluated and, for a benchmark, what was timed on what."""

    if result["kind"] not in ("bench", "bench-env"):
        return dict(result["data"])
    config, meta = flatten(result["config"]), result["meta"]
    return {
        **result["data"],
        **{name: meta.get(name) for name in ("phase", "device", "device_name")},
        # the share of training that logging takes, and the disk the data was read from.
        **{key: config.get(key) for key in sorted(LOG_INTERVALS | {"data.data_dir"})},
    }


def _group(results: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Groups the results that are seeds of one experiment, in the order they come."""

    groups: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        # as JSON, because Python takes 1, 1.0 and True for equal.
        key = json.dumps([result["kind"], _settings(result), _conditions(result)], sort_keys=True)
        groups.setdefault(key, []).append(result)
    return list(groups.values())


def aggregate(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Groups the results that are seeds of one experiment and averages each metric.

    Returns:
        One row per group and metric: {"name", "kind", "metric", "n", "mean", "std", "half_width"}. n counts the
        results that record the metric, std is their sample standard deviation and half_width the 95% confidence
        half-width; both are None for n = 1.
    """

    return [row for group in _group(results) for row in _average(group)]


def _name(group: list[dict[str, Any]]) -> str:
    """Returns the whole words the run names of a group share."""

    names = [result["config"].get("run", {}).get("name", "") for result in group]
    prefix = os.path.commonprefix(names)
    if prefix not in names:
        prefix = re.sub(r"[^_.-]+$", "", prefix) or prefix
    return prefix.rstrip("_-.") or names[0]


def _average(group: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Returns the rows of `aggregate` for one group."""

    rows = []
    for metric in dict.fromkeys(metric for result in group for metric in result["metrics"]):
        values = [result["metrics"][metric] for result in group if metric in result["metrics"]]
        n = len(values)
        std = statistics.stdev(values) if n > 1 else None
        critical = T_95[n - 2] if 1 < n <= len(T_95) + 1 else 1.96
        rows.append(
            {
                "name": _name(group),
                "kind": group[0]["kind"],
                "metric": metric,
                "n": n,
                "mean": statistics.fmean(values),
                "std": std,
                "half_width": None if std is None else critical * std / n**0.5,
            }
        )
    return rows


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
    """

    groups = _group(results)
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
    header = [short_key(key, {*keys, "run", *METRIC_COLUMNS}) for key in columns]
    lines = [[*(["run"] if named else []), *header, *METRIC_COLUMNS]]
    for (_, *cells), same in alike.items():
        for row in (row for group in same for row in _average(group)):
            numbers = ("-" if row[name] is None else f"{row[name]:.4g}" for name in ("mean", "std", "half_width"))
            name = [row["name"]] if named else []
            lines.append([*name, *cells, row["kind"], row["metric"], str(row["n"]), *numbers])
    return "\n\n".join([_align(lines), *_notes(list(alike.values()), columns)])


def _notes(alike: list[list[list[dict[str, Any]]]], columns: list[str]) -> list[str]:
    """Returns what the table has to say about differences that have no column.

    Args:
        alike: the groups, listed together where they share a kind and the value of every column.
    """

    groups = [same[0] for same in alike]  # the others of same are told apart below
    settings = [_settings(group[0]) for group in groups]
    # a setting that only one method has is part of that method, so it is not worth a mention.
    others = [key for key in _differing(settings) if key not in columns and len(_values(key, settings) - {None}) > 1]
    for kind in dict.fromkeys(group[0]["kind"] for group in groups):
        conditions = [_conditions(group[0]) for group in groups if group[0]["kind"] == kind]
        others += [key for key in _differing(conditions) if key not in columns]
    notes = [f"Also different between rows: {', '.join(dict.fromkeys(others))}."] if others else []

    apart = []
    for same in alike:
        if len(same) == 1:
            continue
        found = [{**_settings(group[0]), **_conditions(group[0])} for group in same]
        cells = [[f"{key}={_cell(flat, key)}" for key in _differing(found)] for flat in found]
        apart.append(_align([[_name(group), *line] for group, line in zip(same, cells, strict=True)]))
    if apart:
        heading = "Rows with the same settings that were not averaged, and what differs:"
        notes.append("\n".join([heading, *dict.fromkeys(apart)]))
    return notes


def main() -> None:
    """Prints the table of the result files in the given run directories."""

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "paths",
        nargs="+",
        type=pathlib.Path,
        help="run directories, the directory that holds them, or result files, e.g. runs/",
    )
    args = parser.parse_args()

    try:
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
