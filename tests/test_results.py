"""The results table: grouping result files by everything but the seed, and the statistics of each group."""

import pathlib
import sys
from typing import Any

import pytest

from jepa_playground import results, run


def result(seed: int, accuracy: float, lr: float = 0.1, kind: str = "knn") -> dict[str, Any]:
    return {
        "schema": run.SCHEMA,
        "kind": kind,
        "metrics": {"accuracy": accuracy},
        "config": {"optimization": {"lr": lr}, "run": {"name": f"ijepa_s{seed}", "seed": seed}},
        "data": {"k": 20},
        "meta": {"time": f"t{seed}"},
    }


def test_aggregate_averages_the_seeds_of_one_experiment() -> None:
    (row,) = results.aggregate([result(0, 0.5), result(1, 0.6), result(2, 0.7)])

    assert (row["name"], row["kind"], row["metric"], row["n"]) == ("ijepa", "knn", "accuracy", 3)
    assert row["mean"] == pytest.approx(0.6)
    assert row["std"] == pytest.approx(0.1)
    assert row["half_width"] == pytest.approx(4.303 * 0.1 / 3**0.5)


def test_aggregate_keeps_apart_results_that_differ_in_more_than_the_run_section() -> None:
    rows = results.aggregate([result(0, 0.5), result(1, 0.6, lr=0.2), result(2, 0.7, kind="linear")])

    assert [row["n"] for row in rows] == [1, 1, 1]
    assert all(row["std"] is None and row["half_width"] is None for row in rows)


@pytest.mark.parametrize(
    "names, name",
    [(["ijepa-s1", "ijepa-s2"], "ijepa"), (["ijepa_s1"], "ijepa_s1"), (["run1", "run2"], "run"), (["a", "b"], "a")],
)
def test_a_row_is_named_by_the_whole_words_its_run_names_share(names: list[str], name: str) -> None:
    seeds = [result(seed, 0.5) for seed in range(len(names))]
    for seed, run_name in zip(seeds, names, strict=True):
        seed["config"]["run"]["name"] = run_name

    (row,) = results.aggregate(seeds)

    assert row["name"] == name


def test_aggregate_averages_seeds_that_read_their_data_from_elsewhere_or_log_at_another_interval() -> None:
    first, second = result(0, 0.5), result(1, 0.7)
    first["config"] |= {"data": {"data_dir": "/data", "path": "/data/pusht.lance"}, "logging": {"log_every": 10}}
    second["config"] |= {"data": {"data_dir": "/mnt/data", "path": "/mnt/pusht.lance"}, "logging": {"log_every": 50}}

    (row,) = results.aggregate([first, second])

    assert row["n"] == 2


def test_aggregate_keeps_apart_runs_trained_on_different_datasets() -> None:
    first, second = result(0, 0.5), result(1, 0.7)
    first["config"] |= {"data": {"path": "data/pusht.lance"}}
    second["config"] |= {"data": {"path": "data/reacher.lance"}}
    without = result(2, 0.9)
    without["config"] |= {"data": {"path": None}}

    assert [row["n"] for row in results.aggregate([first, second, without])] == [1, 1, 1]


@pytest.mark.parametrize("kind, counts", [("bench", [1, 1]), ("bench-env", [1, 1]), ("knn", [2])])
def test_aggregate_keeps_apart_bench_results_from_different_hardware_but_not_probes(
    kind: str, counts: list[int]
) -> None:
    def on(device_name: str) -> dict[str, Any]:
        measured = result(0, 0.5, kind=kind)
        measured["meta"] |= {"device": "cuda", "device_name": device_name}
        return measured

    rows = results.aggregate([on("NVIDIA H100"), on("NVIDIA A100")])

    assert [row["n"] for row in rows] == counts


def test_aggregate_averages_each_metric_over_the_results_that_record_it() -> None:
    first, second = result(0, 0.5), result(1, 0.7)
    first["metrics"]["peak_memory_mb"] = 100.0

    rows = {row["metric"]: row for row in results.aggregate([first, second])}

    assert (rows["accuracy"]["n"], rows["accuracy"]["mean"]) == (2, pytest.approx(0.6))
    assert (rows["peak_memory_mb"]["n"], rows["peak_memory_mb"]["mean"]) == (1, 100.0)


def test_cli_prints_one_row_for_three_seeds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for seed, accuracy in enumerate((0.5, 0.6, 0.7)):
        run.write_result(result(seed, accuracy), tmp_path / f"ijepa_s{seed}" / "result-knn.json")
    monkeypatch.setattr(sys, "argv", ["results", *(str(path) for path in sorted(tmp_path.iterdir()))])

    results.main()

    header, row = capsys.readouterr().out.splitlines()
    assert header.split() == ["run", "kind", "metric", "n", "mean", "std", "±95%"]
    assert row.split() == ["ijepa", "knn", "accuracy", "3", "0.6", "0.1", "0.2484"]


def test_cli_reads_the_runs_inside_a_directory_that_holds_no_result_of_its_own(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for seed, accuracy in enumerate((0.5, 0.6, 0.7)):
        run.write_result(result(seed, accuracy), tmp_path / f"ijepa_s{seed}" / "result-knn.json")
    monkeypatch.setattr(sys, "argv", ["results", str(tmp_path)])

    results.main()

    assert capsys.readouterr().out.splitlines()[1].split()[:4] == ["ijepa", "knn", "accuracy", "3"]


@pytest.mark.parametrize("content, message", [(None, "no result-*.json files found."), ("{}", "result file.")])
def test_cli_exits_with_one_line_without_usable_results(
    content: str | None,
    message: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if content is not None:
        (tmp_path / "result-knn.json").write_text(content)
    monkeypatch.setattr(sys, "argv", ["results", str(tmp_path)])

    with pytest.raises(SystemExit) as exit_info:
        results.main()

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.endswith(message + "\n")
