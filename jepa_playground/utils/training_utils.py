"""Utility functions related to training."""

import contextlib
import math
from collections.abc import Iterator

import torch
from torch import nn


def pick_device(name: str = "auto") -> torch.device:
    """Returns the device to run on.

    Args:
        name: the config value `runtime.device`. One of "auto", "cuda", "mps" or "cpu". "auto" picks
            the fastest available device: CUDA, then MPS, then CPU.

    Returns:
        The device.

    Raises:
        ValueError: if name is not one of the four choices.
        RuntimeError: if the named device is not available on this machine.
    """

    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}

    if name == "auto":
        return torch.device(next(device for device, usable in available.items() if usable))

    if name not in available:
        raise ValueError(f"runtime.device is {name!r}. Set it to auto, cuda, mps or cpu.")

    if not available[name]:
        raise RuntimeError(f"runtime.device is {name!r}, which is not available here. Set it to auto or cpu.")

    return torch.device(name)


@contextlib.contextmanager
def eval_mode(model: nn.Module) -> Iterator[None]:
    """Puts a model in eval mode and, at the end, gives each of its modules the mode it had."""

    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, mode in modes:
            module.training = mode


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


def set_lr_and_weight_decay(optimizer: torch.optim.Optimizer, learning_rate: float, weight_decay: float) -> None:
    """Sets the learning rate on every parameter group and the weight decay on the groups marked "decay"."""

    for group in optimizer.param_groups:
        group["lr"] = learning_rate
        if group["decay"]:
            group["weight_decay"] = weight_decay
