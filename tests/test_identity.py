"""The comparisons behind tests/identity.py: which differences between two trees it reports."""

import json
import pathlib
from typing import Any

import pytest
import torch

from tests.identity import compare_configs, compare_runs

LINES = [{"step": 0, "loss": 0.5}, {"step": 1, "loss": 0.25}, {"step": 1, "knn_acc": 0.75}]
WEIGHTS = {"encoder.weight": torch.arange(6.0).view(2, 3), "encoder.count": torch.tensor(3)}


def write_run(path: pathlib.Path, lines: list[dict[str, Any]], weights: dict[str, torch.Tensor]) -> pathlib.Path:
    """Writes the files of a run that `compare_runs` reads, with an optimiser state that no two runs share."""

    path.mkdir()
    (path / "metrics.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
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
        ({"a/b": {**CONFIG, "optimization": {"lr": 0.1, "ema": 1}}}, True, "only on the branch: a/b optimization.ema"),
        ({"a/b": {"data": CONFIG["data"]}}, True, "only on the base: a/b optimization.lr"),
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
    result = compare_configs({"a/b": CONFIG}, branch)

    assert result[0] == same and message in result[1]
