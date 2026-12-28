"""Metrics of how a latent space is spread, read from cached latents of frames."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from jepa_playground import regularizers

DIRECTIONS = 1024


def gaussian_distance(latents: Tensor) -> float:
    """Returns how far latents are from a standard normal, SIGReg's statistic without its factor N.

    The Epps-Pulley statistic averaged over random directions (Balestriero and LeCun 2025, "LeJEPA"). A mean off 0, a
    spread off 1 and a shape that is not Gaussian all raise it, and it does not say which. N independent standard
    normal rows score about 1.06 / N and not 0 (their Theorem 6), and frames of an episode are alike, which raises that
    floor. So compare runs on the same frames. A random direction averages many dimensions, so a low value does not show
    that each dimension is Gaussian. The latent of a method with tokens is their average, which its loss never asked to
    be Gaussian.

    Args:
        latents: [F, D].

    Returns:
        0 for a standard normal, 0.40 for latents collapsed to 0. NaN without a row.
    """

    directions = torch.randn(latents.size(1), DIRECTIONS, generator=torch.Generator().manual_seed(0))
    projections = latents.float() @ F.normalize(directions, dim=0)
    # a few directions at a time, as the statistic holds 17 numbers for each projection.
    return float(torch.cat([regularizers.epps_pulley(part) for part in projections.split(64, dim=1)]).mean())


def isotropy(latents: Tensor) -> float:
    """Returns the participation ratio of the covariance over D, how evenly the variance is spread.

    The ratio is (sum of eigenvalues)^2 / sum of squared eigenvalues (Gao et al. 2017, "A theory of multineuronal
    dimensionality, dynamics and measurement"). It ignores the total variance, so latents shrunk almost to a point can
    score 1. N independent isotropic rows score about 1 / (1 + D / N) and not 1, and less if the rows are alike, as the
    frames of an episode are.

    Args:
        latents: [F, D].

    Returns:
        1 for equal variance in every direction, 1 / D for variance along one. NaN if every row is the same, or there
        is none.
    """

    if not (latents != latents[:1]).any():
        return math.nan
    centred = latents.double() - latents.double().mean(dim=0)
    covariance = centred.T @ centred  # times F, which cancels
    return float(covariance.trace().square() / covariance.square().sum() / latents.size(1))
