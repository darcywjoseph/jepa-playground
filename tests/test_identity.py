"""The comparisons behind tests/identity.py: which differences between two trees it reports."""

import itertools
import json
import pathlib
from typing import Any

import pytest
import torch

from jepa_playground import components
from jepa_playground.config import config_files, load_config
from tests.identity import (
    DATA,
    JOBS,
    NEEDED,
    NEW,
    ONLY,
    RUNS,
    ambiguous,
    arguments,
    cases,
    compare_configs,
    compare_runs,
    lacking,
    matched,
    only,
    settings,
    stale,
)

LINES = [{"step": 0, "loss": 0.5}, {"step": 1, "loss": 0.25}, {"step": 1, "knn_acc": 0.75}]
WEIGHTS = {"encoder.weight": torch.arange(6.0).view(2, 3), "encoder.count": torch.tensor(3)}


def write_run(path: pathlib.Path, lines: list[dict[str, Any]], weights: dict[str, torch.Tensor]) -> pathlib.Path:
    path.mkdir()
    (path / "metrics.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    # The optimiser state is random because compare_runs should ignore it.
    torch.save({"model": weights, "optimizer": {"state": torch.rand(3)}, "step": 2}, path / "ckpt.pt")
    return path


@pytest.mark.parametrize(
    ("lines", "ignore", "same", "message"),
    [
        (LINES, [], True, "same, 3 lines and 2 tensors"),
        ([LINES[0], {"step": 1, "loss": 0.25000000000000006}, LINES[2]], [], False, "step 1: loss is 0.25 on"),
        ([LINES[0], {"step": 1, "loss": 0.25000000000000006}, LINES[2]], ["lo*"], True, "same, 1 lines"),
        (LINES[:2], [], False, "only on the base: knn_acc"),
        (LINES[:2], ["knn_*"], True, "same, 2 lines"),
        ([LINES[0], LINES[2]], [], False, "step 1: loss is 0.25 on the base and nothing on the branch"),
        ([*LINES, {"step": 2, "loss": 0.1}], [], False, "step 2: step is nothing on the base and 2 on the branch"),
        ([{"step": 0, "rank": 4.0}, *LINES], [], False, "only on the branch: rank"),
        ([{"step": 0, "rank": 4.0}, *LINES], ["rank"], True, "same, 3 lines"),
        (LINES, ["*"], False, "no metric to compare"),
    ],
    ids=[
        "equal",
        "last-digit",
        "last-digit-ignored",
        "gone",
        "gone-ignored",
        "line-gone",
        "line-added",
        "new",
        "new-ignored",
        "all-ignored",
    ],
)
def test_both_runs_must_log_the_same_metrics_on_every_line(
    lines: list[dict[str, Any]], ignore: list[str], same: bool, message: str, tmp_path: pathlib.Path
) -> None:
    result = compare_runs(
        write_run(tmp_path / "base", LINES, WEIGHTS), write_run(tmp_path / "branch", lines, WEIGHTS), ignore
    )

    assert result[0] == same and message in result[1]


def test_a_nan_equals_a_nan(tmp_path: pathlib.Path) -> None:
    lines = [{"step": 0, "loss": float("nan")}]
    base, branch = (write_run(tmp_path / side, lines, WEIGHTS) for side in ("base", "branch"))

    assert compare_runs(base, branch, [])[0]


WEIGHT, COUNT = WEIGHTS.values()


@pytest.mark.parametrize(
    ("weights", "same", "message"),
    [
        (WEIGHTS, True, "2 tensors by name"),
        ({**WEIGHTS, "encoder.count": torch.tensor(4)}, False, "1 of 2 tensors differ, compared by name"),
        ({"vit.count": COUNT, "vit.weight": WEIGHT}, True, "2 tensors by value as their names differ"),
        ({"weight": WEIGHT.nextafter(torch.tensor(9.0)), "count": COUNT}, False, "1 of 2 tensors on the base and 1 of"),
        ({"weight": WEIGHT.view(3, 2), "count": COUNT}, False, "1 of 2 tensors on the base and 1 of 2"),
        ({"weight": WEIGHT.double(), "count": COUNT}, False, "1 of 2 tensors on the base and 1 of 2"),
        ({"weight": WEIGHT, "copy": WEIGHT, "count": COUNT}, False, "0 of 2 tensors on the base and 1 of 3"),
        ({"weight": WEIGHT}, False, "1 of 2 tensors on the base and 0 of 1"),
    ],
    ids=["equal", "value", "renamed", "renamed-value", "shape", "dtype", "added-copy", "gone"],
)
def test_weights_must_match_by_name_or_by_value_once_renamed(
    weights: dict[str, torch.Tensor], same: bool, message: str, tmp_path: pathlib.Path
) -> None:
    result = compare_runs(
        write_run(tmp_path / "base", LINES, WEIGHTS), write_run(tmp_path / "branch", LINES, weights), []
    )

    assert result[0] == same and message in result[1]


def test_two_weights_that_swap_names_differ(tmp_path: pathlib.Path) -> None:
    context, target = torch.zeros(2), torch.ones(2)
    base = write_run(tmp_path / "base", LINES, {"context": context, "target": target})
    branch = write_run(tmp_path / "branch", LINES, {"context": target, "target": context})

    assert not compare_runs(base, branch, [])[0]


CONFIG = {"optimization": {"lr": 0.1}, "data": {"augmentations": {"crop": {"p": 0.5}, "flip": {"p": 0.5}}}}


@pytest.mark.parametrize(
    ("branch", "same", "message"),
    [
        ({"a/b": CONFIG}, True, "same, 4 settings in 1 files"),
        ({"a/b": {**CONFIG, "optimization": {"lr": 0.2}}}, False, "a/b optimization.lr is 0.1 on the base and 0.2 on"),
        (
            {"a/b": {**CONFIG, "optimization": {"lr": 0.1, "ema": 1}}},
            True,
            "only on the branch: a/b optimization.ema, 1",
        ),
        ({"a/b": {"data": CONFIG["data"]}}, True, "only on the base: a/b optimization.lr, 0.1"),
        ({"a/b": CONFIG, "a/c": CONFIG}, True, "only on the branch: a/c"),
        (
            {"a/b": {**CONFIG, "data": {"augmentations": {"flip": {"p": 0.5}, "crop": {"p": 0.5}}}}},
            False,
            "a/b data.augmentations is ['crop', 'flip'] on the base and ['flip', 'crop'] on the branch",
        ),
        ({"a/c": CONFIG}, False, "no setting in common"),
    ],
    ids=["equal", "value", "new-key", "key-gone", "new-file", "order", "file-renamed"],
)
def test_a_setting_both_sides_ship_must_be_equal(branch: dict[str, Any], same: bool, message: str) -> None:
    result, line, alone = compare_configs({"a/b": CONFIG}, branch)

    assert result == same and message in "; ".join([line, *alone])


def test_a_setting_whose_form_changed_is_listed_and_not_compared_in_the_configs_of_that_method_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(ONLY, "base", {"lejepa": "model.hidden=3 model.depth=2", "ijepa": ""})
    monkeypatch.setitem(ONLY, "branch", {"lejepa": "model.hidden=[3,3] model.depth=2"})

    def ships(variant: str, hidden: Any, depth: int = 4) -> dict[str, Any]:
        return {"a/b": {"variant": variant, "model": {"hidden": hidden, "depth": depth}}}

    line = "in another form: a/b model.hidden, 8 on the base and [8, 8] on the branch"
    same = "same, 2 settings in 1 files"
    assert compare_configs(ships("lejepa", 8), ships("lejepa", [8, 8])) == (True, same, [line])
    assert not compare_configs(ships("lejepa", 8), ships("lejepa", [8, 8], depth=5))[0]
    assert not compare_configs(ships("ijepa", 8), ships("ijepa", [8, 8]))[0]


@pytest.mark.parametrize("run", [" ".join(case) for case in cases()])
def test_no_run_is_refused_or_could_train_the_same_from_the_wrong_setting(run: str) -> None:
    method, name = run.split()
    path, *overrides = arguments(method, name, "branch", "data")
    config = load_config(path, overrides)

    components.check(config, overrides)
    assert ambiguous(config, [load_config(name) for name in config_files()], NEEDED.get(run, ()), matched(run)) == []


@pytest.mark.parametrize("method", JOBS)
def test_no_two_switches_agree_in_every_run_of_a_method(method: str) -> None:
    # `ambiguous` cannot ask this of one run: of any three switches two are equal.
    runs = []
    for name in RUNS[method]:
        path, *overrides = arguments(method, name, "branch", "data")
        # model.pool switches the encoder's class token on and off.
        chosen = {
            key: value == "class_token" if key == "model.pool" else value
            for key, value in settings(load_config(path, overrides))
        }
        runs.append({key: value for key, value in chosen.items() if type(value) is bool})
    values = {key: [run[key] for run in runs] for key in runs[0]}
    varied = {key: seen for key, seen in values.items() if len(set(seen)) > 1}

    assert [pair for pair in itertools.combinations(varied, 2) if varied[pair[0]] == varied[pair[1]]] == []


RUN: dict[str, dict[str, Any]] = {
    "model": {"depth": 2, "predictor_depth": 5, "drop_path": 0.3},
    "loss": {"target": "ema"},
    "optimization": {"ema": [0.9, 0.97]},
}
SHIPS = {"model": {"depth": 6, "predictor_depth": 4}, "optimization": {"ema": [0.99, 1.0]}}


@pytest.mark.parametrize(
    ("section", "key", "value", "lines"),
    [
        ("model", "depth", 2, []),
        ("model", "predictor_depth", 2, ["model.depth and model.predictor_depth are both 2"]),
        ("optimization", "ema", [0.3, 0.97], ["model.drop_path and optimization.ema[0] are both 0.3"]),
        ("model", "depth", 6, ["model.depth is 6, which is 0, 1 or a value that ships"]),
        ("model", "depth", 1, ["model.depth is 1, which is 0, 1 or a value that ships"]),
        ("model", "depth", True, []),
        ("optimization", "ema", [0.99, 0.97], ["optimization.ema[0] is 0.99, which is 0, 1 or a value that ships"]),
        ("model", "drop_path", 0.0, []),
    ],
    ids=["distinct", "alike", "alike-in-a-list", "ships", "one", "not-a-number", "ships-in-a-list", "needed"],
)
def test_a_number_that_two_settings_share_or_that_ships_is_ambiguous(
    section: str, key: str, value: Any, lines: list[str]
) -> None:
    config = {**RUN, section: {**RUN[section], key: value}}

    assert ambiguous(config, [SHIPS], ["model.drop_path"]) == lines


def test_a_setting_the_run_does_not_use_may_ship() -> None:
    config = {**RUN, "loss": {"target": "stopgrad"}, "optimization": SHIPS["optimization"]}

    assert ambiguous(config, [SHIPS]) == []


def test_a_setting_of_a_part_the_method_cannot_choose_is_always_used() -> None:
    config = {"model": {"projector_hidden": 36}}

    assert ambiguous(config, [config]) == ["model.projector_hidden is 36, which is 0, 1 or a value that ships"]


def test_a_new_key_only_the_branch_sets_is_matched_and_a_renamed_one_is_not(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(ONLY, "base", {"ijepa": "model.width=8"})
    monkeypatch.setitem(ONLY, "branch", {"ijepa": "model.size=8", "ijepa masks": "model.heads=[4,2]"})

    assert only("ijepa masks", "branch") == ["model.size=8", "model.heads=[4,2]"]
    assert matched("ijepa masks") == {"model.heads"} and matched("ijepa shipped") == set()
    config = {"model": {"size": 8, "heads": [4, 2], "depth": 4}}
    assert ambiguous(config, [config], ["model.size", "model.depth"], {"model.heads"}) == []


def test_lacking_names_the_overridden_settings_a_config_does_not_have() -> None:
    assert lacking(RUN, ["model.depth=3", "model.projector=mlp", "loss.target=ema"]) == ["model.projector"]


def test_a_run_listed_as_new_is_stale_once_the_base_has_every_setting_it_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(ONLY, "base", {})
    shipped, *_ = arguments("ijepa", "projector", "base")
    now = load_config(shipped)
    before = {**now, "model": {key: value for key, value in now["model"].items() if key != "projector"}}

    assert stale({"ijepa projector", "ijepa shipped"}, {shipped: now}) == ["ijepa projector", "ijepa shipped"]
    assert stale({"ijepa projector", "ijepa shipped"}, {shipped: before}) == ["ijepa shipped"]


def test_every_run_named_beside_the_runs_exists() -> None:
    assert {*DATA, *NEEDED, *NEW} <= {f"{method} {name}" for method, names in RUNS.items() for name in names}
