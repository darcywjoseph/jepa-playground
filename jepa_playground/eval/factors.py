"""Metrics of whether a factor of variation has a latent dimension of its own, read from cached latents of frames."""

import numpy as np
import torch
from torch import Tensor


def assign(scores: np.ndarray) -> np.ndarray:
    """Returns the columns, one per row and all different, whose entries have the largest sum.

    The Hungarian method, which adds one row at a time along the cheapest path of swaps.

    Args:
        scores: [K, D] with K <= D.

    Returns:
        [K] int.
    """

    rows, columns = scores.shape
    row_price, column_price = np.zeros(rows), np.zeros(columns + 1)
    owner = np.full(columns + 1, -1)  # the row that holds each column; the extra column holds the row being added
    for row in range(rows):
        owner[columns], column = row, columns
        distance, previous = np.full(columns + 1, np.inf), np.zeros(columns + 1, dtype=int)
        visited = np.zeros(columns + 1, dtype=bool)
        while owner[column] >= 0:
            visited[column] = True
            cost = row_price[owner[column]] - scores[owner[column]] - column_price[:columns]
            closer = np.append(~visited[:columns] & (cost < distance[:columns]), False)
            distance[closer], previous[closer] = cost[closer[:columns]], column
            column = int(np.where(visited, np.inf, distance).argmin())
            step = distance[column]
            row_price[owner[visited]] -= step
            column_price[visited] -= step
            distance[~visited] -= step
        while column != columns:
            owner[column] = owner[previous[column]]
            column = previous[column]
    return np.array([np.flatnonzero(owner[:columns] == row)[0] for row in range(rows)], dtype=int)


def _correlation(a: Tensor, b: Tensor) -> Tensor:
    """Returns the Pearson correlation of each column of a [N, D] with the same column of b, 0 if either is constant."""

    a, b = a - a.mean(dim=0), b - b.mean(dim=0)
    return ((a * b).sum(dim=0) / (a.norm(dim=0) * b.norm(dim=0))).nan_to_num(0)


def match(latents: Tensor, factors: Tensor, angles: Tensor, test: Tensor) -> list[tuple[int, float]]:
    """Matches each factor to a latent dimension of its own and returns their Pearson correlation on the test rows.

    The mean correlation coefficient of identifiability work, as in Wang and Gao 2026, "Resolving Rotational Ambiguity
    in JEPA World Models with Anisotropic Predictors". An angle is one factor, the projection of its sine and cosine
    that fits the latent best (Liu et al. 2026, "I Act Therefore I Am"). Wang and Gao's LeWM numbers match and score
    on the same rows, and both papers take absolute correlations, which finds a match in any large latent whose frames are alike. Here the pairs,
    their signs and the projections are fixed on the other rows, so unrelated latents score about 0 and can score below
    it. A low score does not show that the latents lack the factor: a loss that is the same for rotated latents, such
    as LeWM's, does not give a factor a dimension of its own.

    Args:
        latents: [F, D].
        factors: [F, K], each varying both on the test rows and on the others.
        angles: [K] bool, the factors that are angles in radians.
        test: [F] bool, the rows to score; the rest are fitted.

    Returns:
        The dimension and the correlation of each factor, in order. A dimension that never varies correlates 0 with
        everything. Empty if K > D, as there are not enough dimensions.
    """

    if factors.size(1) > latents.size(1):
        return []
    z = latents.double()
    fitted, scored = [], []
    for factor, angle in zip(factors.double().T, angles, strict=True):
        basis = torch.stack([factor.sin(), factor.cos()] if angle else [factor], dim=1)
        basis = basis - basis[~test].mean(dim=0)
        # the least squares fit of each latent, whose sign is that of the correlation on the fitted rows.
        projected = basis @ (torch.linalg.pinv(basis[~test]) @ z[~test])  # [F, D]
        fitted.append(_correlation(projected[~test], z[~test]))
        scored.append(_correlation(projected[test], z[test]))
    if not fitted:
        return []
    dimensions = assign(torch.stack(fitted).numpy()).tolist()
    return [(dimension, float(row[dimension])) for dimension, row in zip(dimensions, scored, strict=True)]
