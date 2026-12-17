"""Device choice, eval mode and rounding for logged values."""

import contextlib
from collections.abc import Iterator
from typing import Any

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


def rounded(values: torch.Tensor) -> Any:
    """Returns values as nested lists of floats with four significant digits, which keeps a logged line short."""

    if values.ndim > 1:
        return [rounded(row) for row in values]
    return [float(f"{value:.4g}") for value in values.tolist()]
