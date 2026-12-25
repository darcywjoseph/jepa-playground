"""Ways to make the prediction target: which encoder encodes it, if the loss reaches it, how it is normalised."""

import dataclasses

import torch
from torch.nn import functional as F


@dataclasses.dataclass(frozen=True)
class Target:
    """One way to make the target.

    Attributes:
        summary: what it does in one line, for the parts command.
        copies: the target encoder is its own copy of the encoder, moved toward it by EMA.
        gradient: the loss backpropagates through the target branch.
    """

    summary: str
    copies: bool
    gradient: bool


EMA = Target("Encodes the target with an EMA copy of the encoder, without gradient.", copies=True, gradient=False)
STOPGRAD = Target("Encodes the target with the encoder itself, without gradient.", copies=False, gradient=False)
BACKPROP = Target("Encodes the target with the encoder itself, with gradient.", copies=False, gradient=True)
TARGETS = {"ema": EMA, "stopgrad": STOPGRAD, "backprop": BACKPROP}


def layer_norm(target: torch.Tensor) -> torch.Tensor:
    """Moves each token of target [..., P] to mean 0 and spread 1, with no learned scale or shift."""

    return F.layer_norm(target, target.shape[-1:])


def unchanged(target: torch.Tensor) -> torch.Tensor:
    """Returns target as it is."""

    return target


TARGET_NORMALIZATIONS = {"layer_norm": layer_norm, "none": unchanged}
