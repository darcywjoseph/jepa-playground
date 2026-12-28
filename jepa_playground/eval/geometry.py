"""Metrics of how a latent space is spread and which frames are close in it, read from cached latents of frames."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from jepa_playground import regularizers
from jepa_playground.eval.factors import coordinates

DIRECTIONS = 1024
NEIGHBOURS = 10
EPISODE_FRAMES = 5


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


def trustworthiness(space: Tensor, embedding: Tensor) -> float:
    """Returns how far the NEIGHBOURS nearest rows of each row of embedding are also its nearest in space.

    A neighbour costs the number of places by which it misses the nearest in space (scikit-learn's formula,
    which it takes from Venna and Kaski 2001). With the arguments swapped this is the continuity.

    Args:
        space: [N, K], the true positions.
        embedding: [N, D], the same rows elsewhere.

    Returns:
        1 if every neighbour is a true one, about 0.5 for unrelated rows. NaN without more than 2 * NEIGHBOURS rows,
        which the scale needs.
    """

    n, k = len(space), NEIGHBOURS
    if n <= 2 * k:
        return math.nan
    # the diagonal puts each row first in its own order, so its nearest neighbour has rank 1.
    near, found = (torch.cdist(rows, rows).fill_diagonal_(-1).argsort() for rows in (space, embedding))
    ranks = near.argsort().gather(1, found[:, 1 : k + 1])
    return float(1 - 2 * (ranks - k).clamp(min=0).sum() / (n * k * (2 * n - 3 * k - 1)))


def neighbourhoods(latents: Tensor, factors: Tensor, angles: list[bool], episode: Tensor) -> tuple[float, float]:
    """Returns the trustworthiness and the continuity of the latents as an embedding of the factors.

    The first falls when the latents put far states next to each other, the second when they pull near states apart.
    Both read EPISODE_FRAMES frames spread evenly over each episode, because the nearest frames of all are the ones
    just before and after, whatever the model. Frames of an episode are still alike, so latents that tell only the
    episodes apart score above 0.5.

    Args:
        latents: [F, D].
        factors: [F, K], each varying. Each is divided by its standard deviation, an angle as its sine and cosine
            by the one they share.
        angles: per factor, whether it is an angle in radians.
        episode: [F], the rows of an episode contiguous and in time order.

    Returns:
        1 and 1 if both spaces have the same neighbours, about 0.5 for unrelated latents. NaN if EPISODE_FRAMES
        frames of each episode come to 2 * NEIGHBOURS or fewer.
    """

    lengths = episode.unique_consecutive(return_counts=True)[1][:, None]
    steps = torch.arange(EPISODE_FRAMES) * (lengths - 1) // (EPISODE_FRAMES - 1)
    rows = (lengths.cumsum(dim=0) - lengths + steps).unique()  # an episode of fewer frames repeats some
    columns = [coordinates(factor, angle) for factor, angle in zip(factors.double().T, angles, strict=True)]
    state = torch.cat([column / column.var(dim=0).sum().sqrt() for column in columns], dim=1)[rows]
    z = latents.double()[rows]
    return trustworthiness(state, z), trustworthiness(z, state)
