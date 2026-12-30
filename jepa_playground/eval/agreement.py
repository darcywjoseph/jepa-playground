"""Metrics of how far the latents of two runs agree on the same frames, and up to what transformation."""

import pathlib
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from jepa_playground.eval import factors, latents
from jepa_playground.eval.dynamics import fit_probe

SETTINGS: dict[str, Any] = {"other": "", "ridge": 1.0, **latents.SETTINGS}
SAME_FRAMES = ("episode", "step", "action")


def compare(mine: Tensor, theirs: Tensor, test: Tensor, ridge: float) -> dict[str, float]:
    """Measures on the test rows how well mine gives theirs, by maps fitted on the other rows.

    An R² here is 1 - squared error / squared distance to the mean, each summed over every dimension.

    Args:
        mine: [F, D].
        theirs: [F, E], the latents of the same frames in another run.
        test: [F] bool, the rows to score.
        ridge: weight penalty of the linear map.

    Returns:
        "matched_pearson" (the mean Pearson correlation of each dimension of theirs with one of mine of its own, the
        pairs and signs chosen on the other rows), "procrustes_r2" (orthogonal Procrustes with one scale), "linear_r2"
        and "linear_cka" (Kornblith et al. 2019, "Similarity of Neural Network Representations Revisited"). The first
        two need D = E and are left out otherwise.
    """

    x, y = (z.double() - z[~test].double().mean(dim=0) for z in (mine, theirs))
    a, b = (z[test] - z[test].mean(dim=0) for z in (x, y))

    def r2(predicted: Tensor) -> float:
        return float(1 - (predicted - y)[test].square().sum() / b.square().sum())

    metrics = {}
    if x.size(1) == y.size(1):
        # correlate each dimension of theirs with each of mine, [E, D].
        fitted = F.normalize(y[~test], dim=0).T @ F.normalize(x[~test], dim=0)
        # centre the raw rows, as a and b are rounding noise and not 0 where a dimension is constant.
        own, other = (z - z.mean(dim=0) for z in (mine[test].double(), theirs[test].double()))
        scored = F.normalize(other, dim=0).T @ F.normalize(own, dim=0)
        dimensions = factors.assign(fitted.abs().numpy())
        metrics["matched_pearson"] = float((fitted.sign() * scored)[:, dimensions].diagonal().mean())
        u, spread, vh = torch.linalg.svd(x[~test].T @ y[~test])
        metrics["procrustes_r2"] = r2(x @ u @ vh * spread.sum() / x[~test].square().sum())
    metrics["linear_r2"] = r2(fit_probe(x, y, ~test, ridge))
    metrics["linear_cka"] = float((a.T @ b).square().sum() / ((a.T @ a).norm() * (b.T @ b).norm()))
    return metrics


def run_agreement(
    run_dir: pathlib.Path,
    settings: dict[str, Any],
    device: torch.device,
    trained: tuple[dict[str, Any], dict[str, Any]],
) -> dict[str, float]:
    """Runs `compare` on the cached latents of a run and of the run in settings["other"].

    Args:
        settings: those of SETTINGS. episodes, test_fraction and seed go to `latents.run_latents`.
        device: for encoding, if the latents are not cached.
        trained: the config and checkpoint of run_dir, from `run.load_trained`.

    Raises:
        FileNotFoundError: if the other run has not been trained.
        ValueError: if the two runs do not hold out the same frames.
    """

    frames = {key: settings[key] for key in latents.SETTINGS}
    mine = latents.run_latents(run_dir, frames, device, trained)
    theirs = latents.run_latents(pathlib.Path(settings["other"]), frames, device)
    # an episode's last action can be NaN, which equals nothing.
    if not all(torch.equal(mine[key].nan_to_num(), theirs[key].nan_to_num()) for key in SAME_FRAMES):
        raise ValueError(f"{run_dir} and {settings['other']} hold out different frames, so their latents do not pair.")
    return compare(mine["latents"], theirs["latents"], mine["test"], settings["ridge"])
