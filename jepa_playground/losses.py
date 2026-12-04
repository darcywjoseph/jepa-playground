"""Prediction losses: each maps (prediction, target) of one shape to a scalar averaged over every element."""

import torch
from torch.nn import functional as F


def smooth_l1(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Squared error below a difference of 1 and absolute error above it."""

    return F.smooth_l1_loss(prediction, target)


def l1(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Absolute error."""

    return (prediction - target).abs().mean()


def mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Squared error."""

    return F.mse_loss(prediction, target)
