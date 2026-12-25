"""The results table: grouping result files by everything but the seed, and the statistics of each group."""

import json
import pathlib
import shlex
import sys
from collections.abc import Callable
from typing import Any

import pytest
import yaml

from jepa_playground import cli, results, run

TOY = pathlib.Path(__file__).parent / "toy_method" / "config.yaml"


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


@pytest.mark.parametrize(
    ("dataset", "counts"),
    [
        ("cifar10", [2]),
        ("cifar100", [2]),
        ("imagenette", [2]),
        ("folder", [1, 1]),
        ("kinetics400", [1, 1]),
        ("a dataset added later", [1, 1]),
    ],
)
def test_runs_with_another_data_dir_are_averaged_only_if_it_holds_the_same_download(
    dataset: str, counts: list[int]
) -> None:
    runs = [trained({"data.dataset": dataset, "data.data_dir": folder}) for folder in ("data", "/mnt/data")]

    assert [row["n"] for row in results.aggregate(runs)] == counts


@pytest.mark.parametrize("kind, counts", [("knn", [2]), ("linear", [2]), ("plan", [2]), ("bench", [1, 1])])
@pytest.mark.parametrize("key", ["logging.log_every", "logging.diagnostics_every"])
def test_only_benchmarks_are_kept_apart_by_how_often_the_run_logs(key: str, kind: str, counts: list[int]) -> None:
    runs = [trained({key: every}) | {"kind": kind} for every in (10, 50)]

    assert [row["n"] for row in results.aggregate(runs)] == counts


def test_benchmarks_that_read_a_download_from_another_disk_are_not_averaged() -> None:
    config = {"data.dataset": "cifar10"}
    runs = [trained({**config, "data.data_dir": folder}) | {"kind": "bench"} for folder in ("data", "/mnt/data")]

    assert [row["n"] for row in results.aggregate(runs)] == [1, 1]


def test_aggregate_keeps_apart_runs_trained_on_different_datasets() -> None:
    first, second = result(0, 0.5), result(1, 0.7)
    first["config"] |= {"data": {"path": "data/pusht.lance"}}
    second["config"] |= {"data": {"path": "data/reacher.lance"}}
    recollected = result(2, 0.8)
    recollected["config"] |= {"data": {"path": "data/v2/pusht.lance"}}
    without = result(3, 0.9)
    without["config"] |= {"data": {"path": None}}

    assert [row["n"] for row in results.aggregate([first, second, recollected, without])] == [1, 1, 1, 1]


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


Printed = Callable[[list[dict[str, Any]]], list[list[str]]]


@pytest.fixture
def printed(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Printed:
    """Writes each result to a run directory of its own and returns the lines the command prints, split into cells."""

    def command(found: list[dict[str, Any]]) -> list[list[str]]:
        for i, one in enumerate(found):
            run.write_result(one, tmp_path / f"{i:03d}" / "result-knn.json")
        monkeypatch.setattr(sys, "argv", ["results", str(tmp_path)])
        results.main()
        lines = capsys.readouterr().out.splitlines()
        return [[cell.strip() for cell in line.split("  ") if cell.strip()] for line in lines]

    return command


def trained(config: dict[str, Any], seed: int = 0, accuracy: float = 0.5, **data: Any) -> dict[str, Any]:
    """Returns the result of a run with config, given by dotted keys."""

    nested: dict[str, Any] = {"run": {"name": f"run_s{seed}", "seed": seed, "dir": f"runs{seed}"}}
    for key, value in config.items():
        *sections, name = key.split(".")
        section = nested
        for part in sections:
            section = section.setdefault(part, {})
        section[name] = value
    return {**result(seed, accuracy), "config": nested, "data": {"k": 20, **data}}


def test_a_swept_grid_is_one_row_per_combination_with_a_column_per_setting(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["jepa-playground"])
    settings = {"optimization.lr": [0.01, 0.001], "optimization.weight_decay": [0.0, 0.5], "optimization.epochs": [1]}
    pathlib.Path("grid.yaml").write_text(yaml.safe_dump({"config": str(TOY), "settings": settings, "seeds": [0, 1]}))
    cli.main(["sweep", "grid.yaml", "--print"])
    for command in capsys.readouterr().out.splitlines():
        cli.main(shlex.split(command)[1:])
    for path in sorted(pathlib.Path("runs").iterdir()):
        cli.main(["eval", str(path), "probe=knn", "--device", "cpu"])
    capsys.readouterr()

    cli.main(["results", "runs"])

    header, *rows = (line.split() for line in capsys.readouterr().out.splitlines())
    assert header == ["lr", "weight_decay", "kind", "metric", "n", "mean", "std", "±95%"]
    assert [row[:5] for row in rows] == [
        [lr, weight_decay, "knn", "accuracy", "2"] for lr in ("0.001", "0.01") for weight_decay in ("0.0", "0.5")
    ]


def test_rows_sort_by_the_settings_with_numbers_by_size_and_each_holds_its_own_mean(printed: Printed) -> None:
    grid = [(lr, depth) for depth in (12, 4) for lr in (1e-3, 1e-5, 0.02)]
    runs = [
        trained({"optimization.lr": lr, "model.depth": depth}, seed, accuracy=depth * lr + seed)
        for seed in (0, 1)
        for lr, depth in grid
    ]

    header, *rows = printed(runs)

    assert header[:2] == ["depth", "lr"]
    assert [(row[0], row[1], row[4], float(row[5])) for row in rows] == [
        (str(depth), str(lr), "2", pytest.approx(depth * lr + 0.5, rel=1e-3))
        for depth in (4, 12)
        for lr in (1e-5, 1e-3, 0.02)
    ]


def test_one_experiment_is_labelled_by_its_run_name_as_no_setting_differs(printed: Printed) -> None:
    assert printed([trained({"model.depth": 4})]) == [
        ["run", "kind", "metric", "n", "mean", "std", "±95%"],
        ["run_s0", "knn", "accuracy", "1", "0.5", "-", "-"],
    ]


@pytest.mark.parametrize(
    ("values", "cells"),
    [
        ([1, "1", True, "true"], ["true", "1", '"1"', '"true"']),
        ([None, "null", 10, 9], ["null", "9", "10", '"null"']),
        ([[0.99, 1.0], [0.9, 1.0], [0.9]], ["[0.9]", "[0.9, 1.0]", "[0.99, 1.0]"]),
        ([0.123456, 0.123457], ["0.123456", "0.123457"]),
        (["mse", "l1"], ["l1", "mse"]),
    ],
    ids=["types", "null", "lists", "close-numbers", "strings"],
)
def test_values_that_differ_in_any_way_get_rows_of_their_own(
    values: list[Any], cells: list[str], printed: Printed
) -> None:
    header, *rows = printed([trained({"phases.pretrain.value": value}) for value in values])

    assert header[0] == "value"
    assert [(row[0], row[3]) for row in rows] == [(cell, "1") for cell in cells]


def test_one_number_written_two_ways_is_one_experiment(tmp_path: pathlib.Path) -> None:
    for seed, lr in enumerate(("1e-3", "0.001")):
        text = json.dumps(trained({"optimization.lr": "LR"}, seed)).replace('"LR"', lr)
        (tmp_path / f"result-{seed}.json").write_text(text)

    (row,) = results.aggregate(results.load_results([tmp_path]))

    assert row["n"] == 2


def test_a_setting_only_some_configs_have_shows_a_dash_for_the_others(printed: Printed) -> None:
    header, *rows = printed([trained({"loss.weight": 0.1, "loss.name": "l1"}), trained({"loss.name": "l1"})])

    assert header[0] == "weight"
    assert [row[0] for row in rows] == ["-", "0.1"]


def test_settings_with_the_same_last_part_or_the_name_of_another_column_keep_more_of_their_key(
    printed: Printed,
) -> None:
    keys = ("phases.pretrain.epochs", "phases.cooldown.epochs", "model.kind")

    header, *rows = printed([trained(dict.fromkeys(keys, value)) for value in (1, 2)])

    assert header[:4] == ["model.kind", "cooldown.epochs", "pretrain.epochs", "kind"]
    assert len(rows) == 2


def test_a_setting_keeps_more_of_its_key_when_a_setting_without_a_column_ends_the_same(printed: Printed) -> None:
    header, *_ = printed([trained({"phases.pretrain.epochs": 5, "phases.cooldown.epochs": n}) for n in (1, 2)])

    assert header[0] == "cooldown.epochs"


def test_folders_of_images_get_a_row_each_and_a_column(printed: Printed) -> None:
    runs = [
        trained({"data.dataset": "folder", "data.data_dir": folder}, seed, accuracy)
        for folder, accuracy in (("setA", 1.0), ("setB", 0.5))
        for seed in (0, 1)
    ]

    header, *rows = printed(runs)

    assert header[0] == "data_dir"
    assert [(row[0], row[3], row[4]) for row in rows] == [("setA", "2", "1"), ("setB", "2", "0.5")]


def test_benchmarks_that_log_at_another_interval_show_it_below_the_table(printed: Printed) -> None:
    lines = printed([trained({"logging.log_every": n}, seed=n) | {"kind": "bench", "meta": {}} for n in (1, 50)])

    assert lines[-2:] == [["run_s1", "logging.log_every=1"], ["run_s50", "logging.log_every=50"]]


def test_augmentations_in_another_order_are_another_experiment(printed: Printed) -> None:
    flip, crop = {"flip": {"p": 0.5}}, {"crop": {"scale": 0.3}}

    header, *rows = printed([trained({"data.augmentations": both}) for both in ({**flip, **crop}, {**crop, **flip})])

    assert header[0] == "augmentations"
    assert [row[0] for row in rows] == ['["crop", "flip"]', '["flip", "crop"]']


def test_methods_get_the_first_column_and_what_only_differs_between_them_is_named_below(printed: Printed) -> None:
    runs = [
        trained({"variant": "ijepa", "loss.ema": 0.9, "model.depth": 4, "optimization.lr": 0.1}),
        trained({"variant": "ijepa", "loss.ema": 0.9, "model.depth": 4, "optimization.lr": 0.2}),
        trained({"variant": "lejepa", "model.depth": 6, "optimization.lr": 0.1}),
    ]

    header, *rows, blank, note = printed(runs)

    assert header[:3] == ["variant", "lr", "kind"]
    assert [row[:2] for row in rows] == [["ijepa", "0.1"], ["ijepa", "0.2"], ["lejepa", "0.1"]]
    assert (blank, note) == ([], ["Also different between rows: model.depth."])


def test_an_evaluation_that_differs_between_rows_is_named_below_the_table(printed: Printed) -> None:
    *_, note = printed([trained({"model.depth": 4}, k=20), trained({"model.depth": 6}, k=5)])

    assert note == ["Also different between rows: k."]


@pytest.mark.parametrize(
    ("config", "data", "cells"),
    [
        ({}, {"checkpoint_epoch": 1}, ["checkpoint_epoch=9", "checkpoint_epoch=1"]),
        ({"runtime.amp": "bf16"}, {"checkpoint_epoch": 9}, ["runtime.amp=none", "runtime.amp=bf16"]),
    ],
    ids=["half-trained", "bookkeeping"],
)
def test_rows_the_settings_do_not_tell_apart_show_their_runs_and_what_differs(
    config: dict[str, Any], data: dict[str, Any], cells: list[str], printed: Printed
) -> None:
    same = {"runtime.amp": "none", "model.depth": 4}

    lines = printed(
        [
            trained(same, checkpoint_epoch=9),
            trained({**same, **config}, seed=1, **data),
            trained({**same, "model.depth": 6}, seed=2, checkpoint_epoch=9),
        ]
    )

    assert lines[0][:3] == ["run", "depth", "kind"]
    assert [(row[0], row[1], row[4]) for row in lines[1:4]] == [
        ("run_s0", "4", "1"),
        ("run_s1", "4", "1"),
        ("run_s2", "6", "1"),
    ]
    assert lines[5:] == [
        ["Rows with the same settings that were not averaged, and what differs:"],
        ["run_s0", cells[0]],
        ["run_s1", cells[1]],
    ]


def test_runs_without_a_result_are_named(printed: Printed, tmp_path: pathlib.Path) -> None:
    (tmp_path / "training").mkdir()
    (tmp_path / "training" / "config.yaml").write_text("variant: ijepa\n")

    *_, note = printed([trained({"model.depth": 4})])

    assert note == [f"No results yet: {tmp_path / 'training'}."]


def test_a_benchmark_of_another_phase_is_not_averaged_in() -> None:
    timed = [trained({"model.depth": 4}) | {"kind": "bench"} for _ in range(2)]
    for one, phase in zip(timed, ("pretrain", "cooldown"), strict=True):
        one["meta"] = {"device": "cpu", "device_name": "cpu", "phase": phase}

    assert [row["n"] for row in results.aggregate(timed)] == [1, 1]
