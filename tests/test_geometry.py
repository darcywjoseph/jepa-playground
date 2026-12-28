"""How Gaussian and how isotropic latents are, on latents whose true value is known by construction."""

import math

import pytest
import torch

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
    # each is the integral over the 17 points, worked out from the characteristic function of the distribution.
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
    # both constants are the integral of the variance of the empirical characteristic function.
    assert geometry.gaussian_distance(normal_rows(500, 64)) == pytest.approx(1.06 / 500, rel=0.1)
    assert geometry.gaussian_shape_distance(normal_rows(500, 64)) == pytest.approx(0.34 / 500, rel=0.1)


def test_gaussian_distance_is_the_sigreg_loss_without_the_number_of_rows() -> None:
    latents = normal_rows(300, 8) * torch.linspace(0.2, 3, 8) + 0.5
    loss = regularizers.sigreg(latents, step=0, num_slices=1024)
    assert geometry.gaussian_distance(latents) == pytest.approx(float(loss) / 300, rel=1e-4)


def test_the_shape_distance_ignores_mean_and_spread_and_still_sees_the_shape() -> None:
    assert geometry.gaussian_shape_distance(2 * NORMAL + 1) == pytest.approx(0, abs=1e-5)
    assert geometry.gaussian_shape_distance(3 * UNIFORM - 5) == pytest.approx(0.0161, rel=5e-3)
    assert geometry.gaussian_shape_distance(0.1 * SIGNS) == pytest.approx(0.103, rel=5e-3)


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
def test_rows_that_are_all_the_same_have_a_distance_but_no_shape_and_no_isotropy(latents: torch.Tensor) -> None:
    assert geometry.gaussian_distance(latents) > 0.1
    assert math.isnan(geometry.gaussian_shape_distance(latents))
    assert math.isnan(geometry.isotropy(latents))


def test_no_rows_give_nan() -> None:
    for metric in (geometry.gaussian_distance, geometry.gaussian_shape_distance, geometry.isotropy):
        assert math.isnan(metric(torch.empty(0, 4)))
