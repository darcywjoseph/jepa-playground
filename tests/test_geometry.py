"""The spread and the neighbourhoods of latents, on latents whose true value is known by construction."""

import math

import pytest
import torch
from sklearn import manifold

from jepa_playground import regularizers
from jepa_playground.eval import geometry

# the quantiles at evenly spaced probabilities stand in for a sample without its noise.
PROBABILITIES = (torch.arange(4000, dtype=torch.float64) + 0.5) / 4000
NORMAL = torch.special.ndtri(PROBABILITIES)[:, None]
SIGNS = torch.tensor([-1.0, 1.0]).repeat(2000)[:, None]
UNIFORM = math.sqrt(12) * (PROBABILITIES - 0.5)[:, None]
LAPLACE = torch.distributions.Laplace(0.0, 1 / math.sqrt(2)).icdf(PROBABILITIES)[:, None]


def normal_rows(count: int, dimensions: int) -> torch.Tensor:
    return torch.randn(count, dimensions, generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize(
    ("latents", "expected"),
    # each is the integral over the 17 points. The exact ones are 0.409, 0.236, 0.444, 0.109, 0.0162 and 0.0165.
    [
        (torch.zeros(4000, 1), 0.402),
        (2 * NORMAL, 0.236),
        (NORMAL + 1, 0.444),
        (SIGNS, 0.103),
        (UNIFORM, 0.0161),
        (LAPLACE, 0.0164),
    ],
    ids=["collapsed", "spread 2", "mean 1", "signs", "uniform", "laplace"],
)
def test_gaussian_distance_of_a_known_distribution(latents: torch.Tensor, expected: float) -> None:
    assert float(f"{geometry.gaussian_distance(latents):.3g}") == expected


def test_independent_standard_normal_rows_score_one_over_their_number_and_not_zero() -> None:
    assert geometry.gaussian_distance(normal_rows(500, 64)) == pytest.approx(1.06 / 500, rel=0.1)


def test_gaussian_distance_is_the_sigreg_loss_without_the_number_of_rows() -> None:
    latents = normal_rows(300, 8) * torch.linspace(0.2, 3, 8) + 0.5
    loss = regularizers.sigreg(latents, step=0, num_slices=1024)
    assert geometry.gaussian_distance(latents) == pytest.approx(float(loss) / 300, rel=1e-4)


def test_isotropy_of_independent_isotropic_rows_falls_short_of_one_by_dimensions_over_rows() -> None:
    assert geometry.isotropy(normal_rows(2000, 192)) == pytest.approx(1 / (1 + 192 / 2000), abs=0.005)


def test_isotropy_follows_the_variances_and_ignores_mean_scale_and_rotation() -> None:
    # rows at plus and minus sqrt(3) and 1 along two axes have variances in the ratio 3 to 1.
    axes = torch.diag(torch.tensor([3.0, 1.0]).sqrt())
    latents = torch.cat([axes, -axes])
    rotation = torch.tensor([[0.6, -0.8], [0.8, 0.6]])

    assert geometry.isotropy(latents) == pytest.approx((3 + 1) ** 2 / (2 * (3**2 + 1**2)))
    assert geometry.isotropy(7 * latents @ rotation + 100) == pytest.approx(0.8, rel=1e-5)
    assert geometry.isotropy(torch.cat([latents, torch.zeros(4, 2)], dim=1)) == pytest.approx(0.4)


@pytest.mark.parametrize("latents", [torch.full((50, 4), 0.1), torch.ones(1, 4)], ids=["collapsed", "one row"])
def test_rows_that_are_all_the_same_have_a_distance_but_no_isotropy(latents: torch.Tensor) -> None:
    assert geometry.gaussian_distance(latents) > 0.1
    assert math.isnan(geometry.isotropy(latents))


def test_too_few_rows_give_nan() -> None:
    for metric in (geometry.gaussian_distance, geometry.isotropy):
        assert math.isnan(metric(torch.empty(0, 4)))
    assert math.isnan(geometry.trustworthiness(normal_rows(20, 2), normal_rows(20, 2)))


def test_trustworthiness_is_one_for_an_isometry_and_that_of_scikit_learn_otherwise() -> None:
    rows = normal_rows(300, 5).double()
    state, latents = rows[:, :2], rows[:, 1:]
    rotation = torch.linalg.qr(normal_rows(6, 2).double()).Q.T

    assert geometry.trustworthiness(state, 3 * state @ rotation + 1) == 1
    for pair in ((state, latents), (latents, state)):
        assert geometry.trustworthiness(*pair) == pytest.approx(manifold.trustworthiness(*pair, n_neighbors=10))


def test_folding_the_state_costs_trustworthiness_and_cutting_it_costs_continuity() -> None:
    state = normal_rows(1000, 2)
    x, y = state.T
    folded, cut = torch.stack([x.abs(), y], dim=1), torch.stack([x + 10 * (x > 0), y], dim=1)

    trustworthiness, continuity = geometry.neighbourhoods(folded, state, [False, False], torch.arange(1000))
    assert trustworthiness < 0.9 and continuity > 0.99
    trustworthiness, continuity = geometry.neighbourhoods(cut, state, [False, False], torch.arange(1000))
    assert continuity < 0.99 and trustworthiness > 0.999


def test_unrelated_latents_score_a_half_even_if_both_hold_still_for_some_frames() -> None:
    # with every frame read, the neighbours would be the 9 others of the same pose.
    rows = normal_rows(1000, 4).repeat_interleave(10, dim=0)
    episode = torch.arange(200).repeat_interleave(50)
    found = geometry.neighbourhoods(rows[:, 2:], rows[:, :2], [False, False], episode)
    assert found == pytest.approx((0.5, 0.5), abs=0.02)


def test_neighbourhoods_wrap_an_angle_and_ignore_the_unit_of_a_factor() -> None:
    uniform = torch.rand(1000, 2, generator=torch.Generator().manual_seed(0))
    # a narrow angle on both sides of 0, so its cosine varies far less than its sine.
    turn, position = 0.6 * (uniform[:, 0] - 0.5), uniform[:, 1]
    latents = torch.stack([turn / 0.6, position], dim=1)
    factors = torch.stack([turn % (2 * math.pi), 500 * position], dim=1)
    found = geometry.neighbourhoods(latents, factors, [True, False], episode=torch.arange(1000))
    assert found == pytest.approx((1, 1), abs=1e-3)
