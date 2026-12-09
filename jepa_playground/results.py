"""A table of result files, averaged over the runs that differ only by seed.

Usage: python -m jepa_playground.results runs/*
"""

import argparse
import json
import os
import pathlib
import re
import statistics
from typing import Any

from jepa_playground import run

# two-sided 95% Student t critical values for 1 to 30 degrees of freedom; 1.96 beyond.
T_95 = (
    *(12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228),
    *(2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086),
    *(2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042),
)


def load_results(paths: list[pathlib.Path]) -> list[dict[str, Any]]:
    """Returns the results in paths: a result file, or a directory holding `result-*.json` files.

    Raises:
        ValueError: if a file is not in the result schema.
    """

    files = [file for path in paths for file in (sorted(path.glob("result-*.json")) if path.is_dir() else [path])]
    results = []
    for file in files:
        result = json.loads(file.read_text())
        if not isinstance(result, dict) or result.get("schema") != run.SCHEMA:
            raise ValueError(f"{file} is not a {run.SCHEMA} result file.")
        results.append(result)
    return results


def _group_key(result: dict[str, Any]) -> str:
    """Returns what seeds of one experiment share: kind, data, config and, for a bench result, the hardware.

    The config leaves out `run` and the other settings in run.RESUME_MAY_CHANGE, which cannot change a result.
    """

    config = {
        section: {name: setting for name, setting in value.items() if f"{section}.{name}" not in run.RESUME_MAY_CHANGE}
        if isinstance(value, dict)
        else value
        for section, value in result["config"].items()
        if section != "run"
    }
    # a bench result measures the machine it ran on; a probe of the same checkpoint scores the same anywhere.
    hardware = [result["meta"]["device"], result["meta"]["device_name"]] if result["kind"] == "bench" else None
    return json.dumps([result["kind"], config, result["data"], hardware], sort_keys=True)


def aggregate(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Groups the results that are seeds of one experiment and averages each metric.

    Returns:
        One row per group and metric: {"name", "kind", "metric", "n", "mean", "std", "half_width"}. n counts the
        results that record the metric, std is their sample standard deviation and half_width the 95% confidence
        half-width; both are None for n = 1.
    """

    groups: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        groups.setdefault(_group_key(result), []).append(result)

    rows = []
    for group in groups.values():
        names = [result["config"].get("run", {}).get("name", "") for result in group]
        prefix = os.path.commonprefix(names)
        if prefix not in names:
            # ijepa-s1 and ijepa-s2 share "ijepa-s", whose last word is cut short.
            prefix = re.sub(r"[^_.-]+$", "", prefix) or prefix
        name = prefix.rstrip("_-.") or names[0]
        for metric in dict.fromkeys(metric for result in group for metric in result["metrics"]):
            values = [result["metrics"][metric] for result in group if metric in result["metrics"]]
            n = len(values)
            std = statistics.stdev(values) if n > 1 else None
            critical = T_95[n - 2] if 1 < n <= len(T_95) + 1 else 1.96
            rows.append(
                {
                    "name": name,
                    "kind": group[0]["kind"],
                    "metric": metric,
                    "n": n,
                    "mean": statistics.fmean(values),
                    "std": std,
                    "half_width": None if std is None else critical * std / n**0.5,
                }
            )
    return rows


def table(rows: list[dict[str, Any]]) -> str:
    """Returns rows as aligned text columns under a header line."""

    columns = ("name", "kind", "metric", "n", "mean", "std", "half_width")
    header = ("run", "kind", "metric", "n", "mean", "std", "±95%")

    def text(value: Any) -> str:
        return "-" if value is None else f"{value:.4g}" if isinstance(value, float) else str(value)

    cells = [header, *(tuple(text(row[column]) for column in columns) for row in rows)]
    widths = [max(len(line[i]) for line in cells) for i in range(len(columns))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip() for line in cells
    )


def main() -> None:
    """Prints the table of the result files in the given run directories."""

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=pathlib.Path, help="run directories or result files, e.g. runs/*")
    args = parser.parse_args()

    try:
        results = load_results(args.paths)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not results:
        parser.error("no result-*.json files found.")
    print(table(aggregate(results)))


if __name__ == "__main__":
    main()
