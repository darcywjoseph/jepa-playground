"""Utility functions related to training."""

import math

import torch
from torch import nn


def sort_parameter_groups(*modules: nn.Module) -> list[dict]:
    """Split parameters into two groups; 1. with weight decay 2. without weight decay.

    Excludes biases and LayerNorm params from weight decay.

    Args:
        *modules: The modules to train.

    Returns:
        Two parameter groups for the optimizer. first has "decay" set to True.
    """

    with_decay: list[nn.Parameter] = []
    without_decay: list[nn.Parameter] = []

    for module in modules:
        for param in module.parameters():
            (without_decay if param.ndim == 1 else with_decay).append(param)

    return [
        {"params": with_decay, "decay": True},
        {"params": without_decay, "decay": False, "weight_decay": 0.0},
    ]


def warmup_steps(total_steps: int, warmup_fraction: float) -> int:
    """Returns the steps a schedule spends on warmup: the nearest whole number to that share of the run.

    A share that rounds to no step means no warmup, so the first step runs at the peak value.

    Raises:
        ValueError: if warmup_fraction is not between 0 and 1.
    """

    if not 0 <= warmup_fraction <= 1:
        raise ValueError(f"warmup_fraction is {warmup_fraction}, but it is a share of the run: set it between 0 and 1.")
    return round(total_steps * warmup_fraction)


def warmup_cosine_schedule(
    step: int,
    total_steps: int,
    warmup_steps: int,
    start: float,
    peak: float,
    end: float,
) -> float:
    """Returns cosine schedule value.

    Args:
        step: Current optimizer step. begins at 0.
        total_steps: Total optimizer steps in training.
        warmup_steps: Steps spent rising on warmup.
        start: Value at step 0.
        peak: Value at the end of warmup.
        end: Value at step == total_steps.

    Returns:
        The value for this step.
    """

    if step < warmup_steps:
        return start + step / warmup_steps * (peak - start)

    progress = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)  # 0 -> 1 after warmup

    return end + (peak - end) * 0.5 * (1.0 + math.cos(math.pi * progress))


def linear_schedule(step: int, total_steps: int, start: float, end: float) -> float:
    """Returns linear schedule.

    Args:
        step: Current optimizer step. begins at 0.
        total_steps: Total optimizer steps in training.
        start: Value at step 0.
        end: Value at step == total_steps.

    Returns:
        The value for this step.
    """

    progress = min(step / max(total_steps, 1), 1.0)

    return start + progress * (end - start)


def set_cosine_schedule(
    optimizer: torch.optim.Optimizer, section: dict, step: int, total_steps: int, warmup_steps: int
) -> tuple[float, float]:
    """Sets the step's learning rate and weight decay on the optimiser and returns both.

    The learning rate warms up from start_lr to lr and falls by a cosine to final_lr. The weight decay goes by a
    cosine from weight_decay to final_weight_decay, or stays at weight_decay in a section without that key.
    """

    learning_rate = warmup_cosine_schedule(
        step, total_steps, warmup_steps, section["start_lr"], section["lr"], section["final_lr"]
    )
    start = section["weight_decay"]
    weight_decay = warmup_cosine_schedule(step, total_steps, 0, start, start, section.get("final_weight_decay", start))
    set_lr_and_weight_decay(optimizer, learning_rate, weight_decay)
    return learning_rate, weight_decay


def set_lr_and_weight_decay(optimizer: torch.optim.Optimizer, learning_rate: float, weight_decay: float) -> None:
    """Sets the learning rate on every parameter group and the weight decay on the groups marked "decay"."""

    for group in optimizer.param_groups:
        group["lr"] = learning_rate
        if group["decay"]:
            group["weight_decay"] = weight_decay
