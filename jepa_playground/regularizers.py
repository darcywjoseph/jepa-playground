"""Regularisers that stop embeddings collapsing: each maps (embeddings [N, D], step) to a scalar, in float32."""

import dataclasses

import torch
from torch.nn import functional as F

# official VICReg coefficients for its variance and covariance terms.
VICREG_VARIANCE_WEIGHT, VICREG_COVARIANCE_WEIGHT = 25.0, 1.0


@dataclasses.dataclass(frozen=True)
class RegularizerInput:
    """Which embeddings a regulariser penalises.

    Attributes:
        summary: what it does in one line, for the parts command.
        includes_target: the target's embeddings are penalised too, not only the context's.
    """

    summary: str
    includes_target: bool


CONTEXT = RegularizerInput("Penalises the embeddings the predictor is given.", includes_target=False)
CONTEXT_AND_TARGET = RegularizerInput(
    "Penalises the target's embeddings too. With masks it needs loss.target=backprop.", includes_target=True
)


def sigreg(embeddings: torch.Tensor, step: int, num_slices: int = 256) -> torch.Tensor:
    """SIGReg (LeJEPA): how far the embeddings are from a standard normal along random directions.

    Projects onto random unit directions and averages the Epps-Pulley statistic of each slice:
    N times the integral of |empirical characteristic function - exp(-t^2 / 2)|^2 * exp(-t^2 / 2), by the trapezoid
    rule at 17 points on [0, 3], doubled for the negative half.

    Args:
        step: seeds the directions, so they change every step and a rerun draws the same ones.
        num_slices: how many directions; LeJEPA uses 256 and LeWM 1024.
    """

    with torch.autocast(embeddings.device.type, enabled=False):
        x = embeddings.float()
        # drawn on the CPU so every device gets the same directions.
        generator = torch.Generator().manual_seed(step)
        directions = torch.randn(x.size(1), num_slices, generator=generator).to(x.device)
        directions = directions / directions.norm(dim=0)

        t = torch.linspace(0, 3, 17, device=x.device)
        dt = t[1] - t[0]
        normal = torch.exp(-t.square() / 2)  # characteristic function of a standard normal
        weights = torch.full_like(t, 2) * dt * normal
        weights[[0, -1]] /= 2

        x_t = (x @ directions).unsqueeze(-1) * t  # [N, S, 17]
        error = (x_t.cos().mean(dim=0) - normal).square() + x_t.sin().mean(dim=0).square()  # [S, 17]
        return ((error @ weights) * x.size(0)).mean()


def variance_term(embeddings: torch.Tensor) -> torch.Tensor:
    """Mean over dimensions of how far each one's standard deviation over the batch falls below 1."""

    std = (embeddings.var(dim=0) + 1e-4).sqrt()
    return F.relu(1 - std).mean()


def covariance_term(embeddings: torch.Tensor) -> torch.Tensor:
    """Sum of the squared off-diagonal entries of the covariance matrix over the batch, divided by D."""

    centred = embeddings - embeddings.mean(dim=0)
    covariance = centred.T @ centred / (embeddings.size(0) - 1)
    off_diagonal = covariance - torch.diag(covariance.diagonal())
    return off_diagonal.square().sum() / embeddings.size(1)


def vicreg(embeddings: torch.Tensor, step: int) -> torch.Tensor:
    """VICReg's variance and covariance terms with the official weights of 25 and 1; step is unused."""

    if embeddings.size(0) < 2:
        raise ValueError(
            f"vicreg needs a batch of at least two embeddings to measure their spread; got {len(embeddings)}."
        )
    with torch.autocast(embeddings.device.type, enabled=False):
        x = embeddings.float()
        return VICREG_VARIANCE_WEIGHT * variance_term(x) + VICREG_COVARIANCE_WEIGHT * covariance_term(x)
