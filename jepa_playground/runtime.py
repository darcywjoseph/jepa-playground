"""Device-specific calls, so the rest of the package never calls `torch.cuda` or `torch.mps` directly.

Each function takes the device in use and does what that device supports: CUDA, MPS (Apple silicon) or CPU.
"""

import contextlib
import logging
import os
import pathlib
import platform
import subprocess
from typing import Any, NamedTuple

import torch
from torch import nn

from jepa_playground import encoder

CGROUP = pathlib.Path("/sys/fs/cgroup")

logger = logging.getLogger(__name__)


class Settings(NamedTuple):
    """The speed settings in effect for a run, after any fallback. Recorded with every run and bench result."""

    amp: str  # "none" or "bf16"
    compile: bool
    fused_adamw: bool
    threads: int
    matmul_precision: str


def keep_files_from_programs(worker: int) -> None:
    """Stops the programs a loader worker starts from inheriting its open files, as a DataLoader's worker_init_fn.

    On macOS torch starts one, torch_shm_manager, that outlives the worker. If it holds the pipe whose closing tells
    the loader that the worker has exited, the loader waits 5 seconds for each worker when it closes.
    """

    for fd in map(int, os.listdir("/dev/fd")):
        if fd > 2:
            with contextlib.suppress(OSError):  # the listing's own file is closed by now
                os.set_inheritable(fd, False)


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


def allowed_cores(cgroup: pathlib.Path = CGROUP) -> int:
    """Returns the CPU cores this process may use: its CPU affinity, capped by a Linux cgroup CPU quota."""

    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    try:
        quota, period = (cgroup / "cpu.max").read_text().split()  # cgroup v2: "800000 100000", or "max 100000"
    except (OSError, ValueError):
        try:
            quota, period = ((cgroup / "cpu" / name).read_text() for name in ("cpu.cfs_quota_us", "cpu.cfs_period_us"))
        except OSError:
            return cores
    if quota.strip() in ("max", "-1"):
        return cores
    return max(1, min(cores, int(quota) // int(period)))


def _compile_error(device: torch.device) -> str | None:
    """Returns why torch.compile cannot train a tiny encoder on device, or None if it can."""

    vit = encoder.VisionTransformer(image_size=8, patch_size=4, embedding_dimension=16, depth=1, num_heads=2)
    try:
        vit.to(device).compile()
        vit(torch.randn(2, 3, 8, 8, device=device)).sum().backward()
    except Exception as error:  # any compiler or backend failure means compile is unusable here
        return f"{type(error).__name__}: {(str(error).splitlines() or [''])[0]}"
    return None


def check(config: dict[str, Any]) -> None:
    """Raises ValueError, in one line, unless the runtime section's amp is none or bf16."""

    if config["amp"] not in ("none", "bf16"):
        raise ValueError(f"runtime.amp is {config['amp']!r}. Set it to none or bf16.")


def setup(device: torch.device, config: dict[str, Any]) -> Settings:
    """Caps the threads at `allowed_cores`, lets CUDA use TF32 for float32 matmuls, and returns the settings in effect.

    Args:
        config: the runtime section. An amp or compile the device cannot honour falls back, logging a warning.

    Raises:
        ValueError: if runtime.amp is not none or bf16.
    """

    check(config)
    torch.set_num_threads(min(torch.get_num_threads(), allowed_cores()))
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    amp = config["amp"]
    # on CPU, autocast keeps layer_norm in bf16, so the V-JEPA 2 losses would not be float32.
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False) if device.type == "cuda" else device.type == "mps"
    if amp == "bf16" and not bf16:
        logger.warning(f"runtime.amp=bf16 is not supported on {device.type}; training in float32.")
        amp = "none"

    compile_ = config["compile"]
    error = _compile_error(device) if compile_ else None
    if error is not None:
        logger.warning(f"runtime.compile=true does not work on {device.type} ({error}); training uncompiled.")
        compile_ = False

    fused = adamw_options(device).get("fused", False)
    return Settings(amp, compile_, fused, torch.get_num_threads(), torch.get_float32_matmul_precision())


def autocast(device: torch.device, settings: Settings) -> contextlib.AbstractContextManager[Any]:
    """Returns bf16 autocast on device if settings.amp is "bf16", else a context that does nothing."""

    if settings.amp == "bf16":
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def compile_modules(settings: Settings, *modules: nn.Module) -> None:
    """Compiles each module in place if settings.compile, so state dict keys and hooks are unchanged.

    A module the compiler fails on raises at its first call rather than running uncompiled, so a run recorded as
    compiled was; `setup` has already fallen back where compiling does not work at all.
    """

    if settings.compile:
        for module in modules:
            module.compile()


def adamw_options(device: torch.device) -> dict[str, Any]:
    """Returns the AdamW keyword arguments for device: the fused kernel on CUDA, the default elsewhere."""

    return {"fused": True} if device.type == "cuda" else {}


def synchronize(device: torch.device) -> None:
    """Waits until all work queued on the device has finished. Does nothing on CPU, which runs eagerly."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def reset_peak_memory(device: torch.device) -> None:
    """Starts a new peak-memory measurement, read later with `peak_memory_bytes`.

    Only CUDA keeps a peak counter. On MPS and CPU this does nothing.
    """

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_bytes(device: torch.device) -> int | None:
    """Returns the device memory in use at its highest since `reset_peak_memory`, as well as the device can tell.

    Returns:
        On CUDA, the peak memory allocated by tensors. On MPS, which has no peak counter, the memory the Metal
        driver holds for this process at the moment of the call: read it right after the work it should
        cover. It includes the allocator's cache, so it is not a true peak and can be above it. On CPU, None.
    """

    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device)
    if device.type == "mps":
        return torch.mps.driver_allocated_memory()
    return None


def device_name(device: torch.device) -> str:
    """Returns a human-readable name for the hardware behind the device, e.g. "NVIDIA H100" or "Apple M5".

    Never raises: when the chip name cannot be read it falls back to the processor or machine type.
    """

    if device.type == "cuda":
        return torch.cuda.get_device_name(device)

    if platform.system() == "Darwin":
        try:
            brand = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True, timeout=5
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            brand = ""
        if brand:
            return brand

    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass  # not Linux

    return platform.processor() or platform.machine() or "unknown"
