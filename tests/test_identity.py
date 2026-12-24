"""The comparison behind tests/identity.py: which differences between two runs it reports."""

import json
import pathlib
from typing import Any

import pytest
import torch

from tests.identity import compare

LINES = [{"step": 0, "loss": 0.5}, {"step": 1, "loss": 0.25}, {"step": 1, "knn_acc": 0.75}]
WEIGHTS = {"encoder.weight": torch.arange(6.0).view(2, 3), "encoder.count": torch.tensor(3)}


def write_run(path: pathlib.Path, lines: list[dict[str, Any]], weights: dict[str, torch.Tensor]) -> pathlib.Path:
    """Writes the files of a run that `compare` reads, with an optimiser state that no two runs share."""

    path.mkdir()
    (path / "metrics.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    torch.save({"model": weights, "optimizer": {"state": torch.rand(3)}, "step": 2}, path / "ckpt.pt")
    return path


@pytest.mark.parametrize(
    ("lines", "ignore", "same", "message"),
    [
        (LINES, [], True, "same, 3 lines and 2 tensors"),
        ([LINES[0], {"step": 1, "loss": 0.25000000000000006}, LINES[2]], [], False, "step 1: loss is 0.25 on"),
        ([LINES[0], {"step": 1, "loss": 0.25000000000000006}, LINES[2]], ["lo*"], True, "same"),
        (LINES[:2], [], True, "only on the base: knn_acc"),
        ([LINES[0], LINES[2]], [], False, "step 1: loss is 0.25 on the base and nothing on the branch"),
        ([*LINES, {"step": 2, "loss": 0.1}], [], False, "step 2: step is nothing on the base and 2 on the branch"),
        ([{"step": 0, "rank": 4.0}, *LINES], [], True, "only on the branch: rank"),
        ([{"step": 0, "total": 0.5}], [], False, "no metric in common"),
    ],
    ids=["equal", "last-digit", "ignored", "gone", "line-gone", "line-added", "new-metric", "nothing-shared"],
)
def test_metrics_both_runs_log_must_be_equal_on_every_line(
    lines: list[dict[str, Any]], ignore: list[str], same: bool, message: str, tmp_path: pathlib.Path
) -> None:
    result = compare(
        write_run(tmp_path / "base", LINES, WEIGHTS), write_run(tmp_path / "branch", lines, WEIGHTS), ignore
    )

    assert result[0] == same and message in result[1]


def test_a_nan_equals_a_nan(tmp_path: pathlib.Path) -> None:
    lines = [{"step": 0, "loss": float("nan")}]

    assert compare(write_run(tmp_path / "base", lines, WEIGHTS), write_run(tmp_path / "branch", lines, WEIGHTS), [])[0]


WEIGHT, COUNT = WEIGHTS.values()


@pytest.mark.parametrize(
    ("weights", "unmatched"),
    [
        ({"vit.count": COUNT, "vit.weight": WEIGHT}, None),
        ({"weight": WEIGHT.nextafter(torch.tensor(9.0)), "count": COUNT}, "1 of 2 tensors on the base and 1 of 2"),
        ({"weight": WEIGHT.view(3, 2), "count": COUNT}, "1 of 2 tensors on the base and 1 of 2"),
        ({"weight": WEIGHT.double(), "count": COUNT}, "1 of 2 tensors on the base and 1 of 2"),
        ({"weight": WEIGHT, "copy": WEIGHT, "count": COUNT}, "0 of 2 tensors on the base and 1 of 3"),
        ({"weight": WEIGHT}, "1 of 2 tensors on the base and 0 of 1"),
    ],
    ids=["renamed", "value", "shape", "dtype", "added-copy", "gone"],
)
def test_weights_must_match_by_value_whatever_their_names(
    weights: dict[str, torch.Tensor], unmatched: str | None, tmp_path: pathlib.Path
) -> None:
    result = compare(write_run(tmp_path / "base", LINES, WEIGHTS), write_run(tmp_path / "branch", LINES, weights), [])

    assert result[0] == (unmatched is None)
    assert unmatched is None or unmatched in result[1]
