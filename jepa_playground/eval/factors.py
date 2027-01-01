"""Metrics of whether a factor of variation has a latent dimension of its own, read from cached latents of frames."""

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F


def assign(scores: np.ndarray) -> np.ndarray:
    """Returns the columns, one per row and all different, whose entries have the largest sum.

    The Hungarian method, which adds one row at a time along the cheapest path of swaps.

    Args:
        scores: [K, D] with K <= D.

    Returns:
        [K] int.
    """

    rows, columns = scores.shape
    cost = np.pad(-scores, ((0, 0), (0, 1)))  # the extra column holds the row being added
    u, v = np.zeros(rows), np.zeros(columns + 1)  # the potentials
    owner = np.full(columns + 1, -1)  # the row that holds each column
    for row in range(rows):
        owner[columns], column = row, columns
        slack, previous = np.full(columns + 1, np.inf), np.zeros(columns + 1, dtype=int)
        visited = np.zeros(columns + 1, dtype=bool)
        while owner[column] >= 0:
            visited[column] = True
            reduced = cost[owner[column]] - u[owner[column]] - v
            closer = ~visited & (reduced < slack)
            slack[closer], previous[closer] = reduced[closer], column
            column = np.where(visited, np.inf, slack).argmin()
            step = slack[column]
            u[owner[visited]] += step
            v[visited] -= step
            slack[~visited] -= step
        while column != columns:
            owner[column] = owner[previous[column]]
            column = previous[column]
    return owner[:columns].argsort()[columns - rows :]  # free columns hold -1 and sort first


def _correlation(a: Tensor, b: Tensor) -> Tensor:
    """Returns the Pearson correlation of each column of a [N, D] with the same column of b, 0 if either is constant."""

    return F.cosine_similarity(a - a.mean(dim=0), b - b.mean(dim=0), dim=0)


def coordinates(factor: Tensor, angle: bool) -> Tensor:
    """Returns a factor [F] as one column, or an angle in radians as two, its sine and cosine."""

    return torch.stack([factor.sin(), factor.cos()] if angle else [factor], dim=1)


def state_coordinates(state: Tensor, names: tuple[str, ...], angles: tuple[str, ...]) -> Tensor:
    """Returns the `coordinates` of each entry of a state [F, K], [F, K, 2] with 0 as the second of a plain number.

    No entry is an angle if names does not have K names, as which entry an angle was is unknown.
    """

    wraps = [name in angles for name in names] if len(names) == state.size(1) else [False] * state.size(1)
    columns = [coordinates(entry, angle) for entry, angle in zip(state.T, wraps, strict=True)]
    return torch.stack([F.pad(column, (0, 2 - column.size(1))) for column in columns], dim=1)


def match(latents: Tensor, factors: Tensor, angles: list[bool], test: Tensor) -> list[tuple[int, float]]:
    """Matches each factor to a latent dimension of its own and returns their Pearson correlation on the test rows.

    The terms of the mean correlation coefficient of identifiability work (Wang and Gao 2026, "Resolving Rotational
    Ambiguity in JEPA World Models with Anisotropic Predictors"). The pairs and signs are chosen on the other rows, so
    unrelated latents score about 0 and can score below it. An angle is one factor, the projection of its sine and
    cosine that fits the latent best (Liu et al. 2026, "I Act Therefore I Am").

    Args:
        latents: [F, D].
        factors: [F, K], each varying both on the test rows and on the others.
        angles: per factor, whether it is an angle in radians.
        test: [F] bool, the rows to score; the rest are fitted.

    Returns:
        The dimension and the correlation of each factor, in order. Empty if K is 0 or above D.
    """

    if not 0 < factors.size(1) <= latents.size(1):
        return []
    z = latents.double()
    fitted, scored = [], []
    for factor, angle in zip(factors.double().T, angles, strict=True):
        basis = coordinates(factor, angle)
        basis = basis - basis[~test].mean(dim=0)
        # the least squares fit fixes the sign on the fitted rows.
        projected = basis @ (torch.linalg.pinv(basis[~test]) @ z[~test])  # [F, D]
        fitted.append(_correlation(projected[~test], z[~test]))
        scored.append(_correlation(projected[test], z[test]))
    dimensions = assign(torch.stack(fitted).numpy()).tolist()
    return [(dimension, float(row[dimension])) for dimension, row in zip(dimensions, scored, strict=True)]
