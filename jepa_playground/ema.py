"""
Exponential Moving Average (EMA) updates for the target encoder.

The target encoder is moved toward the context encoder after each optimiser step via an ema.
"""

import torch
from torch import nn


@torch.no_grad()
def ema_update(target: nn.Module, source: nn.Module, momentum: float) -> None:
    """Move parameter of target a small increment toward the source.

    Args:
        target: the target encoder (ema copy of source). Parameters get changed in place.
        source: the model trained by optimiser (context encoder)
        momentum: value between 0 and 1. 1 indicates a slower change.
    """

    target_params, source_params = tuple(target.parameters()), tuple(source.parameters())
    if len(target_params) != len(source_params):
        raise ValueError(f"target has {len(target_params)} parameters but source has {len(source_params)}.")
    torch._foreach_lerp_(target_params, source_params, 1.0 - momentum)
