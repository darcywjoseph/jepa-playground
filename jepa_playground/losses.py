"""Prediction losses, each averaged over every element of (prediction, target), and their sum with a penalty."""

from collections.abc import Sequence

import torch
from torch.nn import functional as F


def smooth_l1(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Squared error below a difference of 1 and absolute error above it."""

    return F.smooth_l1_loss(prediction, target)


def l1(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Absolute error."""

    return F.l1_loss(prediction, target)


def mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Squared error."""

    return F.mse_loss(prediction, target)


def combine(
    prediction_losses: Sequence[torch.Tensor], regularizer_losses: Sequence[torch.Tensor], regularizer_weight: float
) -> dict[str, torch.Tensor]:
    """Returns {"loss": the mean prediction loss plus regularizer_weight times the mean penalty} and both means.

    The means are "prediction_loss" and "regularizer_loss" (unweighted). Without penalties only "loss" is returned.
    """

    prediction_loss = torch.stack(list(prediction_losses)).mean()
    if not regularizer_losses:
        return {"loss": prediction_loss}
    regularizer_loss = torch.stack(list(regularizer_losses)).mean()
    return {
        "loss": prediction_loss + regularizer_weight * regularizer_loss,
        "prediction_loss": prediction_loss,
        "regularizer_loss": regularizer_loss,
    }
