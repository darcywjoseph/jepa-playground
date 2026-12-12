"""State probes and PCA of a world model's latents, written to analysis.json for the viewer."""

import json
import math
import pathlib
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from jepa_playground import envs
from jepa_playground.eval import diagnostics, latents

SETTINGS: dict[str, Any] = {"env": None, "ridge": 1.0, "frames": 2000, **latents.SETTINGS}
COMPONENTS = 3
FILE = "analysis.json"


def fit_probe(features: Tensor, targets: Tensor, fit: Tensor, ridge: float) -> Tensor:
    """Fits ridge regression on the rows where fit is true and returns predictions for all rows.

    Args:
        features: [F, D], standardised using the fitted rows.
        targets: [F, K].
        fit: [F] bool, at least two true.
        ridge: weight penalty. The bias is not penalised.

    Returns:
        [F, K] float32.
    """

    x = features.double()
    mean, std = x[fit].mean(dim=0), x[fit].std(dim=0).clamp(min=1e-8)
    x = torch.cat([(x - mean) / std, torch.ones(len(x), 1, dtype=torch.float64)], dim=1)
    penalty = ridge * torch.eye(x.size(1), dtype=torch.float64)
    penalty[-1, -1] = 0
    weights = torch.linalg.solve(x[fit].T @ x[fit] + penalty, x[fit].T @ targets[fit].double())
    return (x @ weights).float()


def r_squared(predicted: Tensor, true: Tensor) -> Tensor:
    """Returns R² per column of true [N, K], NaN for constant columns."""

    true, predicted = true.double(), predicted.double()
    residual = (predicted - true).square().sum(dim=0)
    total = (true - true.mean(dim=0)).square().sum(dim=0)
    varies = (true != true[0]).any(dim=0)
    return torch.where(varies, 1 - residual / total, torch.nan)


def principal_components(features: Tensor, count: int) -> tuple[Tensor, Tensor]:
    """Returns the projection onto the first count principal components and the variance ratio of every component.

    Returns:
        [F, count] float32, zero-padded if D < count, and [min(F, D)] float32.
    """

    centred = features.double() - features.double().mean(dim=0)
    _, singular, directions = torch.linalg.svd(centred, full_matrices=False)
    variance = singular.square()
    shares = variance / variance.sum() if variance.sum() > 0 else variance
    projected = centred @ directions[:count].T
    return F.pad(projected, (0, count - projected.size(1))).float(), shares.float()


def _rounded(values: Tensor) -> list[Any]:
    """Returns values as nested lists rounded to 4 significant digits."""

    if values.ndim > 1:
        return [_rounded(row) for row in values]
    return [float(f"{value:.4g}") for value in values.tolist()]


def analyse(
    columns: dict[str, Tensor], column: str, names: tuple[str, ...], ridge: float, frames: int
) -> dict[str, Any]:
    """Fits state probes on train frames, scores them on test frames and runs PCA on all frames.

    Args:
        columns: output of `latents.run_latents`.
        column: the state column.
        names: one per state entry. Falls back to "<column>_<i>" if the count is wrong.
        frames: max test frames to return, taken at a fixed stride so episodes stay in order.

    Returns:
        "column", "names", "r2" (per name, None if constant), "metrics" ("r2" mean, "r2_<name>",
        "effective_rank", "top3_variance"), "variance" (ratio per component) and "frames" ("episode", "step",
        "state", "predicted", "components" per returned frame).

    Raises:
        ValueError: if every state entry is constant on the test frames.
    """

    features, test, state = columns["latents"], columns["test"], columns[column].float()
    if len(names) != state.size(1):
        names = tuple(f"{column}_{index}" for index in range(state.size(1)))
    predicted = fit_probe(features, state, ~test, ridge)
    scores = {
        name: None if score.isnan() else float(score)
        for name, score in zip(names, r_squared(predicted[test], state[test]), strict=True)
    }
    varying = [score for score in scores.values() if score is not None]
    if not varying:
        raise ValueError(f"the {column} column is constant on the test frames.")
    components, shares = principal_components(features, COMPONENTS)

    rows = test.nonzero().flatten()
    rows = rows[:: max(1, math.ceil(len(rows) / frames))]
    metrics = {
        "r2": sum(varying) / len(varying),
        **{f"r2_{name}": score for name, score in scores.items() if score is not None},
        "effective_rank": diagnostics.effective_rank(features),
        "top3_variance": float(shares[:3].sum()),
    }
    return {
        "column": column,
        "names": list(names),
        "r2": scores,
        "metrics": metrics,
        "variance": _rounded(shares),
        "frames": {
            "episode": columns["episode"][rows].tolist(),
            "step": columns["step"][rows].tolist(),
            "state": _rounded(state[rows]),
            "predicted": _rounded(predicted[rows]),
            "components": _rounded(components[rows]),
        },
    }


def run_analysis(
    run_dir: pathlib.Path, settings: dict[str, Any] | None = None, device: torch.device | None = None
) -> dict[str, Any]:
    """Runs `analyse` on a run's cached latents and writes FILE to run_dir.

    Args:
        settings: overrides SETTINGS. env picks the state column and names; episodes, test_fraction and seed go
            to `latents.run_latents`.
        device: for encoding, if the latents are not cached.

    Returns:
        The output of `analyse`.

    Raises:
        FileNotFoundError: if run_dir has no config.yaml or ckpt.pt.
        ValueError: for an unknown env, a run that is not a world model, or data without the state column.
    """

    settings = {**SETTINGS, **(settings or {})}
    if settings["env"] not in envs.ENVS:
        raise ValueError(f"env is {settings['env']!r}; give env= one of: {', '.join(envs.ENVS)}.")
    env = envs.ENVS[settings["env"]]
    columns = latents.run_latents(run_dir, {key: settings[key] for key in latents.SETTINGS}, device)
    if env.state_column not in columns:
        raise ValueError(f"the run's data has no {env.state_column} column, which {settings['env']} needs.")
    document = analyse(columns, env.state_column, env.state_names, settings["ridge"], settings["frames"])
    (run_dir / FILE).write_text(json.dumps({"env": settings["env"], "settings": settings, **document}))
    return document
