"""Device-specific calls, so the rest of the package never calls `torch.cuda` or `torch.mps` directly.

Each function takes the device in use and does what that device supports: CUDA, MPS (Apple silicon) or CPU.
"""

import platform
import subprocess

import torch


def synchronize(device: torch.device) -> None:
    """Waits until all work queued on the device has finished. Does nothing on CPU, which runs eagerly.

    Args:
        device: the device whose queue to wait on.
    """

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def reset_peak_memory(device: torch.device) -> None:
    """Starts a new peak-memory measurement, read later with `peak_memory_bytes`.

    Only CUDA keeps a peak counter. On MPS and CPU this does nothing.

    Args:
        device: the device to measure.
    """

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_bytes(device: torch.device) -> int | None:
    """Returns the device memory in use at its highest since `reset_peak_memory`, as well as the device can tell.

    Args:
        device: the device to measure.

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

    Args:
        device: the device in use. CUDA gives the GPU name; MPS and CPU give the chip name.

    Returns:
        A non-empty name.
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

    return platform.processor() or platform.machine() or "unknown"
