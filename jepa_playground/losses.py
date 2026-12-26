"""Prediction losses, each averaged over every element of (prediction, target), and their sum with a penalty."""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch
from torch.nn import functional as F


class Comparison(NamedTuple):
    """What a training step's prediction loss compared, which a model keeps for the diagnostics.

    Attributes:
        target: the embeddings the targets are made of, [B, ..., P], detached and in float32.
        normalized_target: what the loss compares a prediction with, of the same shape; None if that is target.
        prediction_loss: maps predictions at every position, of the same shape, to the method's prediction loss.
    """

    target: torch.Tensor
    normalized_target: torch.Tensor | None
    prediction_loss: Callable[[torch.Tensor], torch.Tensor]

    @property
    def compared(self) -> torch.Tensor:
        """What the loss compares a prediction with."""

        return self.target if self.normalized_target is None else self.normalized_target


def comparison(
    target: torch.Tensor,
    normalized_target: torch.Tensor,
    prediction_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> Comparison:
    """Returns what a step compared. prediction_loss takes predictions and what they are compared with, in float32."""

    compared = normalized_target.detach().float()
    return Comparison(
        target.detach().float(),
        None if normalized_target is target else compared,
        lambda prediction: prediction_loss(prediction, compared),
    )


def smooth_l1(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Smooth L1: quadratic in the difference below 1 and linear above it."""

    # On MPS, torch before 2.16 raises for tensors that are not contiguous, such as slices along time.
    return F.smooth_l1_loss(prediction.contiguous(), target.contiguous())


def l1(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1: the absolute difference."""

    return F.l1_loss(prediction, target)


def mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """MSE: the squared difference."""

    return F.mse_loss(prediction, target)


def combine(
    prediction_losses: Sequence[torch.Tensor], regularizer_losses: Sequence[torch.Tensor], regularizer_weight: float
) -> dict[str, torch.Tensor]:
    """Returns {"loss": the mean prediction loss plus regularizer_weight times the mean penalty} and both means.

    The means are "prediction_loss" and "regularizer_loss" (unweighted), the second only with penalties.
    """

    prediction_loss = torch.stack(list(prediction_losses)).mean()
    if not regularizer_losses:
        return {"loss": prediction_loss, "prediction_loss": prediction_loss}
    regularizer_loss = torch.stack(list(regularizer_losses)).mean()
    return {
        "loss": prediction_loss + regularizer_weight * regularizer_loss,
        "prediction_loss": prediction_loss,
        "regularizer_loss": regularizer_loss,
    }
