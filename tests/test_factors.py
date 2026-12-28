"""Which latent dimension follows which factor, on latents whose match is known by construction."""

import math

import numpy as np
import pytest
import torch
from scipy.optimize import linear_sum_assignment

from jepa_playground.eval import factors
from jepa_playground.eval.dynamics import fit_probe, r_squared

EPISODES, FRAMES, DIMENSIONS = 50, 40, 192
TEST = torch.arange(EPISODES * FRAMES) >= 30 * FRAMES
NO_ANGLES = torch.zeros(5, dtype=torch.bool)
ONE_ANGLE = torch.tensor([True])


def normal(rows: int, columns: int, seed: int) -> torch.Tensor:
    return torch.randn(rows, columns, generator=torch.Generator().manual_seed(seed))


def slow(columns: int, seed: int) -> torch.Tensor:
    """Independent columns that drift a little around a level of their own in each episode."""

    return normal(EPISODES, columns, seed).repeat_interleave(FRAMES, dim=0) + normal(len(TEST), columns, seed + 1) / 10


def mean(pairs: list[tuple[int, float]]) -> float:
    return sum(pearson for _, pearson in pairs) / len(pairs)


def test_factors_shuffled_scaled_and_flipped_among_noise_are_each_found() -> None:
    truth, latents = normal(len(TEST), 5, seed=0), normal(len(TEST), DIMENSIONS, seed=1)
    places = [100, 3, 191, 0, 42]
    latents[:, places] = truth * torch.tensor([2.0, -1.0, 0.01, -30.0, 1.0]) + 7

    pairs = factors.match(latents, truth, NO_ANGLES, TEST)
    assert [dimension for dimension, _ in pairs] == places
    assert [pearson for _, pearson in pairs] == pytest.approx([1.0] * 5)


def test_a_rotation_keeps_the_linear_readout_and_loses_the_match() -> None:
    truth, latents = normal(len(TEST), 5, seed=0), normal(len(TEST), DIMENSIONS, seed=1)
    latents[:, :5] = truth
    rotated = latents @ torch.linalg.qr(normal(DIMENSIONS, DIMENSIONS, seed=2))[0]

    read = fit_probe(rotated, truth, ~TEST, ridge=1e-6)
    assert r_squared(read[TEST], truth[TEST]).min() > 0.999
    assert mean(factors.match(rotated, truth, NO_ANGLES, TEST)) == pytest.approx(0.2, abs=0.05)


def test_unrelated_latents_with_slow_frames_score_zero_only_when_matched_on_other_frames() -> None:
    trials = [(slow(DIMENSIONS, seed), slow(5, seed + 2)) for seed in range(0, 40, 4)]
    apart = [factors.match(latents, truth, NO_ANGLES, TEST) for latents, truth in trials]
    assert abs(np.mean([mean(pairs) for pairs in apart])) < 0.06
    # without the sign fixed on the other frames, chance alone is well above 0.
    assert np.mean([abs(pearson) for pairs in apart for _, pearson in pairs]) > 0.12

    halves = torch.arange(2 * int(TEST.sum())) < TEST.sum()
    same = [
        factors.match(latents[TEST].repeat(2, 1), truth[TEST].repeat(2, 1), NO_ANGLES, halves)
        for latents, truth in trials
    ]
    assert np.mean([mean(pairs) for pairs in same]) > 0.4


def test_a_match_that_reverses_on_the_test_rows_scores_below_zero() -> None:
    truth = normal(len(TEST), 1, seed=0)
    latents = torch.where(TEST[:, None], -truth, truth)
    assert factors.match(latents, truth, NO_ANGLES[:1], TEST) == [(0, pytest.approx(-1.0))]


def test_a_shifted_cosine_of_an_angle_is_a_match_and_of_a_plain_number_is_not() -> None:
    theta = 2 * math.pi * torch.rand(len(TEST), 1, generator=torch.Generator().manual_seed(0))
    latents = torch.cat([normal(len(TEST), 1, seed=1), (theta - 1).cos()], dim=1)

    assert factors.match(latents, theta, ONE_ANGLE, TEST) == [(1, pytest.approx(1.0))]
    assert factors.match(latents, theta, ~ONE_ANGLE, TEST)[0][1] < 0.8
    # whole turns change nothing that a frame shows.
    turned = theta + 2 * math.pi * torch.arange(len(TEST))[:, None].remainder(3)
    assert factors.match(latents, turned, ONE_ANGLE, TEST) == [(1, pytest.approx(1.0))]


def test_two_factors_that_prefer_one_latent_get_different_ones() -> None:
    truth, noise = normal(len(TEST), 2, seed=0), normal(len(TEST), 2, seed=1)
    # both follow dimension 0 best, and only the second has another that is almost as good.
    latents = torch.stack([truth.sum(dim=1), truth[:, 1] + 1.2 * noise[:, 0], noise[:, 1]], dim=1)

    assert [factors.match(latents, truth[:, [k]], NO_ANGLES[:1], TEST)[0][0] for k in (0, 1)] == [0, 0]
    assert [dimension for dimension, _ in factors.match(latents, truth, NO_ANGLES[:2], TEST)] == [0, 1]


def test_a_dimension_that_never_varies_follows_nothing() -> None:
    truth = normal(len(TEST), 1, seed=0)
    latents = torch.cat([torch.full_like(truth, 0.1), truth], dim=1)

    assert factors.match(latents, truth, NO_ANGLES[:1], TEST)[0][0] == 1
    assert factors.match(latents[:, :1], truth, NO_ANGLES[:1], TEST) == [(0, 0.0)]


def test_more_factors_than_dimensions_or_no_factor_give_no_pairs() -> None:
    truth = normal(len(TEST), 3, seed=0)
    assert factors.match(truth[:, :2], truth, NO_ANGLES[:3], TEST) == []
    assert factors.match(truth, truth[:, :0], NO_ANGLES[:0], TEST) == []


def test_the_assignment_is_as_good_as_that_of_scipy() -> None:
    rng = np.random.default_rng(0)
    for trial in range(500):
        rows = int(rng.integers(1, 8))
        scores = rng.random((rows, int(rng.integers(rows, 12))))
        if trial % 2:
            scores = scores.round(1)  # ties
        columns = factors.assign(scores)
        assert len(set(columns.tolist())) == rows
        assert scores[np.arange(rows), columns].sum() == pytest.approx(
            scores[linear_sum_assignment(scores, maximize=True)].sum()
        )
