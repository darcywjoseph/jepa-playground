"""The results table: grouping result files by everything but the seed, and the statistics of each group."""

import json
import pathlib
import statistics
import sys
from collections.abc import Callable
from typing import Any

import pytest

from jepa_playground import results, run
from jepa_playground.eval.world import wilson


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
    half = 4.303 * 0.1 / 3**0.5
    assert (row["low"], row["high"], row["episodes"]) == (pytest.approx(0.6 - half), pytest.approx(0.6 + half), None)


def test_aggregate_keeps_apart_results_that_differ_in_more_than_the_run_section() -> None:
    rows = results.aggregate([result(0, 0.5), result(1, 0.6, lr=0.2), result(2, 0.7, kind="linear")])

    assert [row["n"] for row in rows] == [1, 1, 1]
    assert all(row["std"] is None and row["low"] is None and row["high"] is None for row in rows)


def planned(seed: int, outcomes: list[tuple[bool, bool]]) -> dict[str, Any]:
    """Returns the result of planning episodes, each given as (whether it starts at its goal, whether it succeeds)."""

    others = [success for solved, success in outcomes if not solved]
    metrics = {
        "success_rate": statistics.fmean(success for _, success in outcomes),
        "solved_at_start": statistics.fmean(solved for solved, _ in outcomes),
        "success_rate_unsolved": statistics.fmean(others),
        "seconds": 3.0,
    }
    episodes = [
        {"episode": index, "step": 0, "solved_at_start": solved, "success": success}
        for index, (solved, success) in enumerate(outcomes)
    ]
    return {**result(seed, 0.0, kind="plan"), "metrics": metrics, "episodes": episodes}


# 10 of 60 episodes start at their goal, and all of those and 35 of the others succeed.
SIXTY = [(True, True)] * 10 + [(False, True)] * 35 + [(False, False)] * 15


def test_the_success_rates_of_one_planning_run_have_the_wilson_interval_of_their_episodes() -> None:
    rows = {row["metric"]: row for row in results.aggregate([planned(0, SIXTY)])}

    assert {metric: row["episodes"] for metric, row in rows.items()} == {
        "success_rate": 60,
        "solved_at_start": None,
        "success_rate_unsolved": 50,
        "seconds": None,
    }
    for metric, successes in (("success_rate", 45), ("success_rate_unsolved", 35)):
        assert (rows[metric]["low"], rows[metric]["high"]) == wilson(successes, rows[metric]["episodes"])
    assert rows["success_rate_unsolved"]["low"] == pytest.approx(0.562, abs=5e-4)
    for metric in ("solved_at_start", "seconds"):
        assert (rows[metric]["low"], rows[metric]["high"]) == (None, None)


def test_one_planning_run_that_does_not_list_its_episodes_has_no_interval() -> None:
    one = planned(0, SIXTY)
    del one["episodes"]

    rows = results.aggregate([one])

    assert all((row["low"], row["high"], row["episodes"]) == (None, None, None) for row in rows)


def test_the_interval_of_several_planning_runs_is_over_their_seeds_and_may_pass_one() -> None:
    all_but_one = [(False, True)] * 49 + [(False, False)]
    rows = results.aggregate([planned(0, all_but_one), planned(1, [(False, True)] * 50)])

    row = next(row for row in rows if row["metric"] == "success_rate")
    half = 12.706 * statistics.stdev([0.98, 1.0]) / 2**0.5
    assert (row["low"], row["high"], row["episodes"]) == (pytest.approx(0.99 - half), pytest.approx(0.99 + half), None)
    assert row["high"] > 1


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
@pytest.mark.parametrize(
    ("key", "values"),
    [
        ("logging.log_every", (10, 50)),
        ("logging.diagnostics_every", (10, 50)),
        ("logging.diagnostics", ("basic", "full")),
    ],
)
def test_only_benchmarks_are_kept_apart_by_how_often_and_how_much_the_run_logs(
    key: str, values: tuple[Any, Any], kind: str, counts: list[int]
) -> None:
    runs = [trained({key: value}) | {"kind": kind} for value in values]

    assert [row["n"] for row in results.aggregate(runs)] == counts


@pytest.mark.parametrize("kind, counts", [("knn", [2]), ("plan", [2]), ("bench", [1, 1])])
def test_only_benchmarks_are_kept_apart_by_the_number_of_loader_workers(kind: str, counts: list[int]) -> None:
    # a benchmark records the number of workers it timed.
    timed = [{"num_workers": n} if kind == "bench" else {} for n in (1, 4)]
    runs = [trained({"data.num_workers": n}, **timed[i]) | {"kind": kind} for i, n in enumerate((1, 4))]

    assert [row["n"] for row in results.aggregate(runs)] == counts


@pytest.mark.parametrize("kind", ["knn", "plan", "bench"])
@pytest.mark.parametrize("key", ["eval.knn_every", "logging.media_every", "logging.snapshot_every"])
def test_results_of_every_kind_are_averaged_across_how_often_the_run_does_what_bench_leaves_out(
    key: str, kind: str
) -> None:
    runs = [trained({key: every}) | {"kind": kind} for every in (None, 1)]

    assert [row["n"] for row in results.aggregate(runs)] == [2]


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


@pytest.mark.parametrize(
    ("max_steps", "ends", "half_trained"),
    [(None, [(9, 114), (9, 104), (9, 112)], (4, 57)), (100, [(8, 100), (9, 100), (8, 100)], (4, 57))],
)
@pytest.mark.parametrize("section", ["optimization", "phases.pretrain"])
def test_finished_seeds_are_averaged_when_an_epoch_is_another_number_of_steps_for_each(
    section: str, max_steps: int | None, ends: list[tuple[int, int]], half_trained: tuple[int, int]
) -> None:
    config = {f"{section}.epochs": 10, f"{section}.max_steps": max_steps}
    runs = [
        trained(config, seed, checkpoint_epoch=epoch, checkpoint_step=step)
        for seed, (epoch, step) in enumerate([*ends, half_trained])
    ]

    assert [row["n"] for row in results.aggregate(runs)] == [3, 1]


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
    assert header.split() == ["run", "kind", "metric", "n", "mean", "std", "low", "high"]
    assert row.split() == ["ijepa", "knn", "accuracy", "3", "0.6", "0.1", "0.3516", "0.8484"]


@pytest.mark.parametrize(
    "content, message",
    [
        (None, "no result-*.json files found."),
        ("{}", "result file."),
        *(
            (
                json.dumps(result(0, 0.5) | {"metrics": {"accuracy": 0.5, "lr": broken}}),
                "result-knn.json has a metric that is not a number: lr.",
            )
            for broken in (None, "0.1")
        ),
    ],
)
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


def outcomes(both: int, only_a: int, only_b: int, neither: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Returns the results of two planners on the same starts, the second with its episodes in another order."""

    pairs = [(True, True)] * both + [(True, False)] * only_a + [(False, True)] * only_b + [(False, False)] * neither
    a, b = (planned(0, [(False, pair[side]) for pair in pairs]) for side in (0, 1))
    shared = {"env": "toy", "goal_offset_steps": 25, "eval_budget": 50}
    a["data"], b["data"] = {**shared, "planner": "cem"}, {**shared, "planner": "random"}
    b["episodes"].reverse()
    return a, b


Compared = Callable[[dict[str, Any], dict[str, Any]], str]


@pytest.fixture
def compared(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Compared:
    """Writes two results to files and returns what the command prints when it compares them."""

    def command(a: dict[str, Any], b: dict[str, Any]) -> str:
        files = [tmp_path / "a.json", tmp_path / "b.json"]
        for one, file in zip((a, b), files, strict=True):
            run.write_result(one, file)
        monkeypatch.setattr(sys, "argv", ["results", "--paired", *map(str, files)])
        results.main()
        return capsys.readouterr().out

    return command


@pytest.mark.parametrize("only_a, only_b, p", [(5, 3, "0.7266"), (10, 1, "0.01172")])
def test_two_planning_results_are_compared_by_the_episodes_only_one_of_them_solves(
    only_a: int, only_b: int, p: str, compared: Compared, tmp_path: pathlib.Path
) -> None:
    text = compared(*outcomes(20, only_a, only_b, 60 - only_a - only_b))

    rows = [line.split() for line in text.splitlines()]
    assert ["a", str(tmp_path / "a.json"), f"{(20 + only_a) / 80:.4g}", str(only_a)] in rows
    assert ["b", str(tmp_path / "b.json"), f"{(20 + only_b) / 80:.4g}", str(only_b)] in rows
    assert f"a - b: {(only_a - only_b) / 80:.4g} (95% interval " in text
    assert f"p = {p} (exact McNemar test, 80 episodes)" in text
    assert "the two results on these starts, with one draw of the planner's noise, since `seed` sets both." in text


def test_a_planning_result_does_not_differ_from_itself(compared: Compared) -> None:
    one, _ = outcomes(30, 6, 0, 14)

    text = compared(one, one)

    assert "a - b: 0 (95% interval -" in text
    assert "p = 1 (" in text


@pytest.mark.parametrize(
    "counts, low, high",
    [
        ((36, 12, 2, 0), 0.0569, 0.3404),
        ((20, 12, 2, 16), 0.0562, 0.3292),
        ((54, 0, 0, 0), -0.0664, 0.0664),
        ((27, 0, 0, 27), -0.0351, 0.0351),
    ],
)
def test_the_interval_of_a_paired_difference_is_that_of_the_paper(
    counts: tuple[int, int, int, int], low: float, high: float
) -> None:
    """Method 10 in Table III of Newcombe (1998), whose e, f, g and h are both, only a, only b and neither."""

    a, b = outcomes(*counts)

    found = results.paired(a["episodes"], b["episodes"][::-1])

    assert (found["low"], found["high"]) == (pytest.approx(low, abs=5e-5), pytest.approx(high, abs=5e-5))


def test_swapping_two_planning_results_flips_the_sign_and_keeps_p(compared: Compared) -> None:
    a, b = outcomes(36, 12, 2, 0)

    assert "a - b: 0.2 (95% interval 0.05693 to 0.3404)\np = 0.01294 (" in compared(a, b)
    assert "a - b: -0.2 (95% interval -0.3404 to -0.05693)\np = 0.01294 (" in compared(b, a)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"episodes": None}, "b.json lists no planned episodes."),
        ({"start": 3}, "planned with a different `episodes` or `seed`, or on different held-out data."),
        ({"without_one": "a"}, "their episodes start from different places."),
        ({"without_one": "b"}, "their episodes start from different places."),
        ({"env": "pusht"}, "they differ in env (toy and pusht)."),
        ({"goal_offset_steps": 50}, "they differ in goal_offset_steps (25 and 50)."),
        ({"eval_budget": 100}, "they differ in eval_budget (50 and 100)."),
    ],
)
def test_planning_results_that_do_not_share_their_starts_and_goals_are_refused_in_one_line(
    change: dict[str, Any], message: str, compared: Compared, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = outcomes(5, 3, 2, 10)
    if "episodes" in change:
        del b["episodes"]
    elif "start" in change:
        b["episodes"][0]["step"] = change["start"]
    elif "without_one" in change:
        {"a": a, "b": b}[change["without_one"]]["episodes"].pop()
    else:
        b["data"] |= change

    with pytest.raises(SystemExit) as exit_info:
        compared(a, b)

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err.splitlines()[-1]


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


def test_the_table_says_what_the_interval_of_one_planning_run_covers(printed: Printed) -> None:
    lines = printed([planned(0, SIXTY)])

    assert lines[0] == ["run", "kind", "metric", "n", "mean", "std", "low", "high"]
    assert ["ijepa_s0", "plan", "success_rate_unsolved", "1", "0.7", "-", "0.5625", "0.809"] in lines
    assert ["ijepa_s0", "plan", "solved_at_start", "1", "0.1667", "-", "-", "-"] in lines
    assert ["ijepa_s0", "plan", "seconds", "1", "3", "-", "-", "-"] in lines
    note = [
        "The interval of a row with n = 1 covers the episodes drawn, not another training seed or another draw of the "
        "planner's noise."
    ]
    assert lines[-1] == note
    assert note not in printed([planned(0, SIXTY), planned(1, SIXTY)])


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


PHASES = {"variant": "vjepa2", "phases.pretrain.num_frames": 16, "phases.cooldown.num_frames": 64}


def value(step: int, seed: int = 0, phase: str = "", kind: str = "knn") -> float:
    """A metric that no other step, seed, phase or kind has."""

    return step + seed / 10 + 1000 * ("", "pretrain", "cooldown").index(phase) + 5000 * (kind == "linear")


Snapshots = Callable[..., pathlib.Path]


@pytest.fixture
def snapshots(tmp_path: pathlib.Path) -> Snapshots:
    """Returns a function that writes the results of a run's snapshots, each with the `value` of its step."""

    def write(
        steps: list[int],
        seed: int = 0,
        config: dict[str, Any] | None = None,
        phase: str = "",
        kind: str = "knn",
        **data: Any,
    ) -> pathlib.Path:
        name = "_".join(
            [*(f"{key}{setting}" for key, setting in (config or {}).items() if key != "variant"), f"s{seed}"]
        )
        path = tmp_path / "runs" / name / "snapshots"
        for step in steps:
            at: dict[str, Any] = {"checkpoint_step": step, "checkpoint_epoch": step // 4, "snapshot": True}
            at |= {"checkpoint_phase": phase} if phase else {}
            one = trained(config or {}, seed, value(step, seed, phase, kind), **data, **at) | {"kind": kind}
            # not padded with zeros, so that the names of the folders are not in the order of the steps.
            run.write_result(one, path / f"{phase}-{step}".strip("-") / f"result-{kind}.json")
        return path

    return write


@pytest.fixture
def rows(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Callable[..., list[dict[str, str]]]:
    """Returns a function that runs the command on paths and gives each row of its table by column."""

    def command(*paths: pathlib.Path) -> list[dict[str, str]]:
        monkeypatch.setattr(sys, "argv", ["results", *map(str, paths)])
        results.main()
        lines = capsys.readouterr().out.split("\n\n")[0].splitlines()
        header, *cells = ([cell.strip() for cell in line.split("  ") if cell.strip()] for line in lines)
        return [dict(zip(header, line, strict=True)) for line in cells]

    return command


Rows = Callable[..., list[dict[str, str]]]


def test_each_kind_of_snapshot_result_shows_its_own_steps_by_size(snapshots: Snapshots, rows: Rows) -> None:
    path = snapshots([8, 16, 100])
    snapshots([16], kind="linear")

    found = rows(path)

    assert list(found[0]) == ["run", "kind", "metric", "step", "n", "mean", "std", "low", "high"]
    assert [(row["kind"], row["step"], float(row["mean"])) for row in found] == [
        *(("knn", str(step), value(step)) for step in (8, 16, 100)),
        ("linear", "16", value(16, kind="linear")),
    ]
    # a snapshot given alone is labelled too.
    assert [row["step"] for row in rows(path / "16")] == ["16", "16"]


def test_seeds_are_averaged_at_each_step_over_those_that_have_it(snapshots: Snapshots, rows: Rows) -> None:
    paths = [snapshots([8, 16, 100], seed=0), snapshots([8, 100], seed=1), snapshots([100, 200], seed=2)]

    found = rows(*paths)

    seeds = {8: [0, 1], 16: [0], 100: [0, 1, 2], 200: [2]}
    assert [(row["run"], row["step"], row["n"]) for row in found] == [
        ("run", str(step), str(len(at))) for step, at in seeds.items()
    ]
    for row, (step, at) in zip(found, seeds.items(), strict=True):
        assert float(row["mean"]) == pytest.approx(statistics.fmean(value(step, seed) for seed in at), abs=0.05)
    assert [row["std"] for row in found] == ["0.07071", "-", "0.1", "-"]


def test_seeds_that_reach_a_step_in_different_epochs_are_averaged_there(
    snapshots: Snapshots, rows: Rows, tmp_path: pathlib.Path
) -> None:
    config = {"optimization.max_steps": 1000}
    for seed, (epoch, accuracy) in enumerate([(4, 0.25), (3, 0.5), (4, 0.9)]):
        path = snapshots([500], seed, config)
        at = {"checkpoint_step": 1000, "checkpoint_epoch": epoch}
        run.write_result(trained(config, seed, accuracy, **at, snapshot=True), path / "1000" / "result-knn.json")
        run.write_result(trained(config, seed, accuracy + 0.05, **at), path.parent / "result-knn.json")

    found = rows(*(tmp_path / "runs").glob("*/snapshots"), tmp_path / "runs")

    assert [(row["step"], row["n"], row["mean"]) for row in found] == [
        ("500", "3", "500.1"),
        ("1000", "3", "0.55"),
        ("1000 (final)", "3", "0.6"),
    ]


def test_seeds_that_end_an_epoch_at_different_steps_are_averaged_there_and_show_the_mean_step(
    snapshots: Snapshots, rows: Rows, tmp_path: pathlib.Path
) -> None:
    config = {"optimization.max_steps": None}
    for seed, length in enumerate((57, 52, 58)):
        path = snapshots([], seed, config)
        for epoch in (0, 1):
            at = {"checkpoint_step": (epoch + 1) * length, "checkpoint_epoch": epoch}
            one = trained(config, seed, epoch + seed / 4, **at, snapshot=True)
            run.write_result(one, path / str(epoch) / "result-knn.json")
        run.write_result(trained(config, seed, 2 + seed / 4, **at), path.parent / "result-knn.json")

    found = rows(*(tmp_path / "runs").glob("*/snapshots"), tmp_path / "runs")

    assert [(row["step"], row["n"], row["mean"]) for row in found] == [
        ("56", "3", "0.25"),
        ("111", "3", "1.25"),
        ("111 (final)", "3", "2.25"),
    ]
    (curve,) = results.curves(results.load_results(list((tmp_path / "runs").glob("*/snapshots/*"))))
    assert (curve["steps"], curve["values"], curve["n"]) == ([56, 111], [0.25, 1.25], [3, 3])


def test_seeds_share_the_step_or_the_epoch_by_the_max_steps_of_the_phase_they_were_measured_in(
    snapshots: Snapshots, rows: Rows, tmp_path: pathlib.Path
) -> None:
    config = {"phases.pretrain.max_steps": 100, "phases.cooldown.max_steps": None}
    for seed, ends in enumerate(
        ({"pretrain": (8, 100), "cooldown": (4, 57)}, {"pretrain": (9, 100), "cooldown": (4, 52)})
    ):
        path = snapshots([], seed, config)
        for phase, (epoch, step) in ends.items():
            at: dict[str, Any] = {"checkpoint_phase": phase, "checkpoint_epoch": epoch, "checkpoint_step": step}
            run.write_result(trained(config, seed, **at, snapshot=True), path / phase / "result-knn.json")

    found = rows(*(tmp_path / "runs").glob("*/snapshots"))

    assert [(row["phase"], row["n"]) for row in found] == [("pretrain", "2"), ("cooldown", "2")]


def test_the_phases_of_a_run_come_in_the_order_of_its_config(snapshots: Snapshots, rows: Rows) -> None:
    for seed in (0, 1):
        snapshots([8, 100], seed, PHASES, "cooldown")
        path = snapshots([16, 100], seed, PHASES, "pretrain")

    found = rows(*path.parents[1].glob("*/snapshots"))

    expected = [("pretrain", 16), ("pretrain", 100), ("cooldown", 8), ("cooldown", 100)]
    assert [(row["phase"], row["step"], row["n"]) for row in found] == [(phase, str(n), "2") for phase, n in expected]
    assert [float(row["mean"]) for row in found] == [
        pytest.approx(value(step, phase=phase) + 0.05, abs=0.5) for phase, step in expected
    ]


def test_the_result_of_the_finished_run_has_a_row_of_its_own_after_its_last_snapshot(
    snapshots: Snapshots, rows: Rows, tmp_path: pathlib.Path
) -> None:
    for config, phase in (({"variant": "ijepa"}, ""), (PHASES, "cooldown")):
        path = snapshots([8, 100], config=config, phase=phase)
        final = trained(config, accuracy=0.25, checkpoint_step=100, checkpoint_epoch=25)
        run.write_result(final, path.parent / "result-knn.json")

        found = rows(path.parent, path)

        assert [(row["step"], row["n"], float(row["mean"])) for row in found] == [
            *((str(step), "1", value(step, phase=phase)) for step in (8, 100)),
            ("100 (final)", "1", 0.25),
        ]
        assert [row.get("phase", "") for row in found] == [phase] * 3
        # without the snapshots folder the table is the one of finished runs.
        (row,) = rows(path.parent)
        assert ("step" not in row, row["n"], float(row["mean"])) == (True, "1", 0.25)


def test_a_benchmark_beside_snapshots_shows_the_phase_it_timed(
    snapshots: Snapshots, rows: Rows, tmp_path: pathlib.Path
) -> None:
    path = snapshots([8], config=PHASES, phase="cooldown")
    speeds = {"cooldown": 0.25, "pretrain": 0.75}
    for phase, speed in speeds.items():
        timed = trained(PHASES, accuracy=speed) | {"kind": "bench"}
        timed["meta"] = {"device": "cpu", "device_name": "cpu", "phase": phase}
        run.write_result(timed, tmp_path / "bench" / f"result-{phase}.json")

    found = [row for row in rows(path, tmp_path / "bench") if row["kind"] == "bench"]

    assert [(row["phase"], row["step"], float(row["mean"])) for row in found] == [
        ("pretrain", "-", 0.75),
        ("cooldown", "-", 0.25),
    ]


def test_experiments_and_evaluations_that_differ_keep_a_curve_each(
    snapshots: Snapshots, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    slow, fast = ({"model.depth": 4, "optimization.lr": lr} for lr in (0.1, 0.2))
    paths = [snapshots([8, 100], seed, slow) for seed in (0, 1)] + [snapshots([8], 0, fast)]
    paths.append(snapshots([8, 100], 2, fast, episodes=50))
    monkeypatch.setattr(sys, "argv", ["results", *map(str, paths)])

    results.main()

    table, *notes = capsys.readouterr().out.split("\n\n")
    header, *lines = (line.split() for line in table.splitlines())
    assert header == ["run", "lr", "kind", "metric", "step", "n", "mean", "std", "low", "high"]
    assert [(line[1], line[4], line[5]) for line in lines] == [
        *(("0.1", "8", "2"), ("0.1", "100", "2"), ("0.2", "8", "1")),
        *(("0.2", "8", "1"), ("0.2", "100", "1")),
    ]
    # the steps have a column, so they are not listed as a difference.
    assert [line.split() for line in notes[-1].splitlines()[1:]] == [
        ["run_s0", "episodes=-"],
        ["run_s2", "episodes=50"],
    ]


def test_a_seed_averaged_in_more_than_once_is_named_below_the_table(printed: Printed) -> None:
    config, renamed = {"optimization.lr": 0.01}, {"optimization.lr": 0.01, "run.name": "run_lr=0.01_s1"}
    runs = [trained(config, seed) for seed in (0, 1)] + [trained(renamed, 1), trained({"optimization.lr": 0.1}, 1)]

    _, row, _, *notes = printed(runs)

    assert row[3] == "3"
    assert notes == [[], ["Counted more than once in n: seed 1 (run_s1, run_lr=0.01_s1)."]]


@pytest.mark.parametrize(
    ("max_steps", "ends", "note"),
    [
        (None, [(9, 114), (9, 104), (9, 448)], ["Final step differs within a row: 104 to 448 (run)."]),
        (100, [(8, 100), (2, 100), (9, 100)], ["Final epoch differs within a row: 2 to 9 (run)."]),
        (None, [(9, 114), (9, 114), (9, 114)], []),
    ],
)
def test_the_range_of_final_steps_or_epochs_in_a_row_is_given_below_the_table(
    max_steps: int | None, ends: list[tuple[int, int]], note: list[str], printed: Printed
) -> None:
    config = {"optimization.max_steps": max_steps}
    lines = printed(
        [trained(config, seed, checkpoint_epoch=epoch, checkpoint_step=step) for seed, (epoch, step) in enumerate(ends)]
    )

    assert [line for line in lines[2:] if line] == [[line] for line in note]


def test_neither_a_benchmark_run_twice_nor_the_steps_of_one_seed_count_as_a_seed_given_twice(
    printed: Printed, snapshots: Snapshots, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    timed = trained({}) | {"kind": "bench"}
    assert len(printed([timed, timed])) == 2

    monkeypatch.setattr(sys, "argv", ["results", str(snapshots([8, 16]))])
    results.main()
    assert "Counted" not in capsys.readouterr().out


def test_the_note_on_snapshot_results_names_the_folders_that_were_not_given(
    snapshots: Snapshots, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    given, other = snapshots([8], seed=0), snapshots([8], seed=1)
    monkeypatch.setattr(sys, "argv", ["results", str(given.parents[1]), str(given)])

    results.main()

    assert capsys.readouterr().out.splitlines()[-1].endswith(f"To see them, give: {other}.")
