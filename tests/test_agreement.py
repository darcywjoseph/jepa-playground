"""How far two sets of latents agree, on pairs whose relation is known by construction and on two tiny LeWM runs."""

import json
import pathlib
import sys

import pytest
import torch

from jepa_playground.eval import __main__ as eval_cli
from jepa_playground.eval import agreement, latents
from tests.test_factors import DIMENSIONS, TEST, normal
from tests.test_lewm import train_tiny_run

CPU = torch.device("cpu")
MINE = normal(len(TEST), DIMENSIONS, seed=0)
ROTATION = torch.linalg.qr(normal(DIMENSIONS, DIMENSIONS, seed=1))[0]


def compare(theirs: torch.Tensor) -> dict[str, float]:
    return agreement.compare(MINE, theirs, TEST, ridge=1.0)


def test_latents_shuffled_flipped_scaled_and_shifted_agree_fully() -> None:
    signs = normal(1, DIMENSIONS, seed=2).sign()
    order = torch.randperm(DIMENSIONS, generator=torch.Generator().manual_seed(3))
    for theirs in (MINE, 5 * (MINE * signs)[:, order] + 7):
        assert list(compare(theirs).values()) == pytest.approx([1.0] * 4, abs=1e-4)


def test_dimensions_that_all_follow_the_same_one_are_matched_to_different_ones() -> None:
    assert compare(MINE[:, :1].expand_as(MINE))["matched_pearson"] == pytest.approx(1 / DIMENSIONS, abs=0.01)


def test_a_rotation_loses_only_the_match_of_single_dimensions() -> None:
    found = compare(MINE @ ROTATION)
    assert found.pop("matched_pearson") < 0.3
    assert list(found.values()) == pytest.approx([1.0] * 3, abs=1e-4)


def test_only_a_linear_map_recovers_stretched_latents() -> None:
    found = compare(MINE * torch.logspace(-1, 1, DIMENSIONS) @ ROTATION)
    assert found["linear_r2"] == pytest.approx(1.0, abs=1e-4)
    assert found["procrustes_r2"] < 0.8 and found["linear_cka"] < 0.8


def test_unrelated_latents_do_not_agree_but_their_cka_is_above_zero() -> None:
    found = compare(normal(len(TEST), DIMENSIONS, seed=4))
    assert abs(found["matched_pearson"]) < 0.02 and found["procrustes_r2"] < 0.02 and found["linear_r2"] < 0
    assert found["linear_cka"] == pytest.approx(DIMENSIONS / (DIMENSIONS + int(TEST.sum())), rel=0.05)


def test_the_match_is_fitted_on_the_train_rows_and_scored_on_the_test_rows() -> None:
    found = compare(MINE + normal(len(TEST), DIMENSIONS, seed=5) * ~TEST[:, None])
    assert found["matched_pearson"] == pytest.approx(1.0) and found["linear_cka"] == pytest.approx(1.0)


def test_dimensions_matched_on_the_train_rows_score_zero_if_they_follow_others_on_the_test_rows() -> None:
    theirs = 2 * MINE * ~TEST[:, None] + MINE.roll(1, dims=1)
    assert abs(compare(theirs)["matched_pearson"]) < 0.02


def test_dimensions_that_are_constant_on_the_test_rows_score_zero() -> None:
    constant = torch.where(TEST[:, None], 1e6, MINE)
    assert agreement.compare(constant, constant, TEST, ridge=1.0)["matched_pearson"] == 0


def test_latents_of_another_width_have_only_the_metrics_that_allow_it() -> None:
    found = compare(MINE[:, :5])
    assert found.keys() == {"linear_r2", "linear_cka"} and found["linear_r2"] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("column", ["episode", "step", "action"])
def test_only_runs_that_hold_out_the_same_frames_are_compared(column: str, monkeypatch: pytest.MonkeyPatch) -> None:
    mine = {"latents": MINE, "test": TEST, **{key: normal(len(TEST), 1, seed=0) for key in agreement.SAME_FRAMES}}
    mine["action"][-1] = torch.nan  # as after the last frame of an episode
    runs = {"a": mine, "b": {**mine, column: normal(len(TEST), 1, seed=1)}}
    monkeypatch.setattr(latents, "run_latents", lambda run_dir, *_: runs[str(run_dir)])

    def run_agreement(other: str) -> dict[str, float]:
        return agreement.run_agreement(pathlib.Path("a"), {**agreement.SETTINGS, "other": other}, CPU, ({}, {}))

    assert run_agreement("a")["linear_cka"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="a and b hold out different frames"):
        run_agreement("b")


def test_the_eval_command_compares_two_seeds_and_a_run_with_itself(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = (train_tiny_run(tmp_path / str(seed), f"run.seed={seed}") for seed in (0, 1))
    found = {}
    for other in (first, second):
        task = f"agreement other={other} test_fraction=0.5 ridge=1e-6"
        monkeypatch.setattr(sys, "argv", ["eval", str(first), *task.split(), "--device", "cpu"])
        eval_cli.main()
        result = json.loads((first / "result-agreement.json").read_text())
        assert result["data"]["other"] == str(other)
        found[other] = result["metrics"]

    assert list(found[first].values()) == pytest.approx([1.0] * 4, abs=1e-4)
    assert found[second].keys() == found[first].keys() and max(found[second].values()) < 0.99
