"""Time a config's training step and its data pipeline separately.

Usage:
    python -m jepa_playground.bench <config.yaml> [section.key=value ...] [--phase NAME] [--out file.json]

Model step:
    One fixed batch of fake data, reused for every step, so no data loading is timed.

Data:
    The loader as configured, with no model. `--data-batches 0` skips it.

The bottleneck is whichever half delivers fewer samples per second.
"""

import argparse
import json
import math
import pathlib
import platform
import subprocess
import time
from collections.abc import Callable, Sequence, Sized
from datetime import UTC, datetime
from typing import Any, NamedTuple, cast

import torch
from torch import nn
from torch.utils.data import DataLoader

from jepa_playground import runtime
from jepa_playground.config import load_config
from jepa_playground.utils import training_utils
from jepa_playground.variants.ijepa import train as ijepa_train
from jepa_playground.variants.ijepa.model import IJEPA
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa.model import VJEPA
from jepa_playground.variants.vjepa2 import train as vjepa2_train
from jepa_playground.variants.vjepa2 import train_ac

SCHEMA = "jepa.result/v1"
SKIPPED_BATCHES = 2  # worker start-up and first touch of the data
CPU = torch.device("cpu")
PACKAGE_DIR = pathlib.Path(__file__).parent


class Setup(NamedTuple):
    """What bench needs from one variant, made by that variant's function in SETUPS.

    Attributes:
        step: runs one training step on the fixed batch, as the variant's training loop does.
        batch_size: samples per step (for V-JEPA 2-AC, episodes).
        optimizer: the optimiser the step uses; its parameters are the trainable ones.
        modules: every module the step uses, for the total parameter count.
        real_loader: builds the loader exactly as configured, real data included. Called only for the data half.
    """

    step: Callable[[], None]
    batch_size: int
    optimizer: torch.optim.Optimizer
    modules: tuple[nn.Module, ...]
    real_loader: Callable[[], DataLoader]


def with_fake_data(config: dict[str, Any]) -> dict[str, Any]:
    """Returns a copy of config with data.fake_data set, so building it reads nothing from disk."""

    return {**config, "data": {**config["data"], "fake_data": True}}


def fixed_batch(loader: DataLoader) -> tuple[Any, int]:
    """Returns one batch made in this process from the loader's dataset and collator, and its size.

    Samples wrap around when the dataset is smaller than a batch. Fake Kinetics holds 16 clips and the shipped
    batch is 32, so the loader itself, which drops a partial last batch, would yield nothing.

    Args:
        loader: a loader with a batch size and a map-style dataset.

    Returns:
        (batch, batch_size), the batch as the training loop receives it.
    """

    size = len(cast(Sized, loader.dataset))
    batch_size = cast(int, loader.batch_size)
    return loader.collate_fn([loader.dataset[i % size] for i in range(batch_size)]), batch_size


def set_peak_hyperparameters(optimizer: torch.optim.Optimizer, optimization: dict[str, Any]) -> None:
    """Sets the config's peak learning rate, and its weight decay on the groups that decay, once for all steps."""

    for group in optimizer.param_groups:
        group["lr"] = optimization["lr"]
        if group["decay"]:
            group["weight_decay"] = optimization["weight_decay"]


def ema_jepa_step(
    model: IJEPA | VJEPA,
    optimizer: torch.optim.Optimizer,
    momentum: float,
    inputs: torch.Tensor,
    context: torch.Tensor | list[torch.Tensor],
    targets: list[torch.Tensor],
) -> Callable[[], None]:
    """Returns one training step of a model with an EMA target encoder, on a fixed batch already on the device."""

    def step() -> None:  # mirrors the loop body in variants/{ijepa,vjepa,vjepa2}/train.py
        loss = model(inputs, context, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        model.update_target_encoder(momentum)

    return step


def setup_ijepa(config: dict[str, Any], phase: str | None, device: torch.device) -> Setup:
    """I-JEPA: the model and optimiser from ijepa/train.py, and one fake CIFAR-10 batch with block masks."""

    model, optimizer, loader = ijepa_train.build(with_fake_data(config), device)
    (images, _, context_idx, target_idxs), batch_size = fixed_batch(loader)
    set_peak_hyperparameters(optimizer, config["optimization"])
    # the EMA schedule's first value; the update costs the same at any momentum.
    momentum = config["optimization"]["ema"][0]
    step = ema_jepa_step(
        model, optimizer, momentum, images.to(device), context_idx.to(device), [t.to(device) for t in target_idxs]
    )
    return Setup(step, batch_size, optimizer, (model,), lambda: ijepa_train.build(config, CPU)[2])


def setup_vjepa(config: dict[str, Any], phase: str | None, device: torch.device) -> Setup:
    """V-JEPA: the model and optimiser from vjepa/train.py, and one fake Kinetics batch with tube masks."""

    model, optimizer, loader = vjepa_train.build(with_fake_data(config), device)
    (videos, _, context_idxs, target_idxs), batch_size = fixed_batch(loader)
    set_peak_hyperparameters(optimizer, config["optimization"])
    momentum = config["optimization"]["ema"][0]
    step = ema_jepa_step(
        model,
        optimizer,
        momentum,
        videos.to(device),
        [c.to(device) for c in context_idxs],
        [t.to(device) for t in target_idxs],
    )
    return Setup(step, batch_size, optimizer, (model,), lambda: vjepa_train.build(config, CPU)[2])


def setup_vjepa2(config: dict[str, Any], phase: str | None, device: torch.device) -> Setup:
    """V-JEPA 2: one phase's model and optimiser from vjepa2/train.py, and one fake Kinetics batch."""

    if phase is None:
        raise ValueError(f"V-JEPA 2 trains in phases; pass one of: {', '.join(config['phases'])}.")
    model, optimizer, loader = vjepa2_train.build(with_fake_data(config), phase, device)
    (videos, _, context_idxs, target_idxs), batch_size = fixed_batch(loader)
    set_peak_hyperparameters(optimizer, config["optimization"])
    step = ema_jepa_step(
        model,
        optimizer,
        config["optimization"]["ema"],
        videos.to(device),
        [c.to(device) for c in context_idxs],
        [t.to(device) for t in target_idxs],
    )
    return Setup(step, batch_size, optimizer, (model,), lambda: vjepa2_train.build(config, phase, CPU)[2])


def setup_vjepa2_ac(config: dict[str, Any], phase: str | None, device: torch.device) -> Setup:
    """V-JEPA 2-AC: the frozen encoder, predictor and optimiser from train_ac.py, and one toy-episode batch."""

    vit, predictor, optimizer, loader = train_ac.build(config, device)
    (frames, states, actions), batch_size = fixed_batch(loader)
    frames, states, actions = frames.to(device), states.to(device), actions.to(device)
    set_peak_hyperparameters(optimizer, config["optimization"])
    auto_steps = config["loss"]["auto_steps"]

    def step() -> None:  # mirrors the loop body in variants/vjepa2/train_ac.py
        z = train_ac.encode_frames(vit, frames)
        teacher_loss, rollout_loss = train_ac.ac_loss(predictor, z, actions, states, auto_steps)
        loss = teacher_loss + rollout_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return Setup(step, batch_size, optimizer, (vit, predictor), lambda: train_ac.build(config, CPU)[3])


SETUPS: dict[str, Callable[[dict[str, Any], str | None, torch.device], Setup]] = {
    "ijepa": setup_ijepa,
    "vjepa": setup_vjepa,
    "vjepa2": setup_vjepa2,
    "vjepa2_ac": setup_vjepa2_ac,
}


def resolve_variant(config: dict[str, Any], phase: str | None) -> str:
    """Returns the config's variant after checking that it is known and that phase fits the config.

    Args:
        config: a loaded config.
        phase: the phase to measure. Required for a config with `phases` (V-JEPA 2), refused for any other.

    Returns:
        The variant name, a key of SETUPS.

    Raises:
        ValueError: if the variant key is missing or unknown, or phase is missing, unwanted or unknown.
    """

    known = ", ".join(SETUPS)
    if "variant" not in config:
        raise ValueError(f"The config has no variant key. Add a top-level `variant:` set to one of: {known}.")
    variant = config["variant"]
    if variant not in SETUPS:
        raise ValueError(f"variant is {variant!r}, which bench does not know. Set it to one of: {known}.")

    phases = config.get("phases")
    if phases is None and phase is not None:
        raise ValueError(f"--phase {phase} was given, but this {variant} config has no phases. Leave --phase out.")
    if phases is not None and phase is None:
        raise ValueError(f"This {variant} config trains in phases. Pass --phase with one of: {', '.join(phases)}.")
    if phases is not None and phase not in phases:
        raise ValueError(f"--phase {phase} is not in the config. Phases: {', '.join(phases)}.")

    return variant


def percentile(values: Sequence[float], q: float) -> float:
    """Returns the q-th percentile of values, interpolating linearly between the two nearest ranks.

    This is numpy.percentile's default method: with the values sorted, the percentile sits at position
    (len - 1) * q / 100.

    Example:
        >>> percentile([1.0, 2.0, 3.0, 4.0], 50)
        2.5

    Args:
        values: at least one number, in any order.
        q: the percentile, from 0 to 100.

    Returns:
        The percentile.

    Raises:
        ValueError: if values is empty or q is outside [0, 100].
    """

    if not values:
        raise ValueError("percentile needs at least one value.")
    if not 0 <= q <= 100:
        raise ValueError(f"q is {q}; it must be between 0 and 100.")

    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def bottleneck(model_samples_per_second: float, data_samples_per_second: float) -> str:
    """Returns "data" if the data pipeline delivers fewer samples per second than the model step uses, else "model"."""

    return "data" if data_samples_per_second < model_samples_per_second else "model"


def time_model_steps(
    step: Callable[[], None], warmup: int, steps: int, device: torch.device
) -> tuple[list[float], int | None]:
    """Runs warmup untimed steps, then times each of steps steps.

    The device is synchronised before each clock read, so a step's time includes the work it queued on the
    device, and warmup work is finished before timing starts.

    Args:
        step: one training step.
        warmup: untimed steps first (compilation, allocator growth, first-call costs).
        steps: timed steps; at least 1.
        device: the device the step runs on.

    Returns:
        (seconds per timed step, in order; peak memory in bytes over the timed steps, or None where the device
        cannot tell, see runtime.peak_memory_bytes).
    """

    for _ in range(warmup):
        step()
    runtime.synchronize(device)
    runtime.reset_peak_memory(device)

    seconds = []
    for _ in range(steps):
        start = time.perf_counter()
        step()
        runtime.synchronize(device)
        seconds.append(time.perf_counter() - start)

    return seconds, runtime.peak_memory_bytes(device)


def time_data(loader: DataLoader, batches: int) -> tuple[float, int]:
    """Times the loader alone: skips SKIPPED_BATCHES batches, then times up to batches batches.

    Args:
        loader: the loader to time. Nothing it yields is moved to a device.
        batches: batches to time, at least 1. Fewer are timed if the loader runs out.

    Returns:
        (samples per second over the timed batches, number of batches timed).

    Raises:
        ValueError: if the loader has too few batches to time any.
    """

    available = len(loader) - SKIPPED_BATCHES
    if available < 1:
        raise ValueError(
            f"The data loader has {len(loader)} batches of {loader.batch_size}, but timing needs at least "
            f"{SKIPPED_BATCHES + 1} ({SKIPPED_BATCHES} are skipped as start-up). Use a smaller data.batch_size, "
            "more data, or --data-batches 0."
        )
    timed = min(batches, available)

    iterator = iter(loader)
    for _ in range(SKIPPED_BATCHES):
        next(iterator)

    samples = 0
    start = time.perf_counter()
    for _ in range(timed):
        samples += len(next(iterator)[0])
    seconds = time.perf_counter() - start

    return samples / seconds, timed


def git_state(directory: pathlib.Path = PACKAGE_DIR) -> tuple[str | None, bool | None]:
    """Returns (HEAD commit, whether the work tree has changes) for the repo holding directory, or (None, None)."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=directory, capture_output=True, text=True, check=True).stdout

    try:
        return git("rev-parse", "HEAD").strip(), bool(git("status", "--porcelain").strip())
    except (OSError, subprocess.CalledProcessError):
        return None, None


def run_bench(
    config: dict[str, Any], phase: str | None = None, warmup: int = 10, steps: int = 30, data_batches: int = 20
) -> dict[str, Any]:
    """Measures the model step and the data pipeline of a config and returns a result.

    Args:
        config: a loaded config with a `variant` key. The device comes from runtime.device.
        phase: the V-JEPA 2 phase to measure; None for any other variant.
        warmup: untimed model steps before timing.
        steps: timed model steps.
        data_batches: data batches to time; 0 skips the data half and the bottleneck.

    Returns:
        {"schema", "kind": "bench", "metrics", "config", "data", "meta"}. metrics holds numbers only.

    Raises:
        ValueError: if the variant or phase is wrong (see resolve_variant), or the loader is too short to time.
    """

    started = datetime.now(UTC)
    variant = resolve_variant(config, phase)
    device = training_utils.pick_device(config["runtime"]["device"])
    setup = SETUPS[variant](config, phase, device)

    seconds, memory = time_model_steps(setup.step, warmup, steps, device)
    milliseconds = [1000 * s for s in seconds]
    median = percentile(milliseconds, 50)
    model_rate = setup.batch_size / (median / 1000)

    metrics: dict[str, float | int] = {
        "model_step_ms_median": median,
        "model_step_ms_p10": percentile(milliseconds, 10),
        "model_step_ms_p90": percentile(milliseconds, 90),
        "model_samples_per_second": model_rate,
    }
    if memory is not None:
        metrics["peak_memory_mb"] = memory / 2**20
    metrics["parameters_trainable"] = sum(p.numel() for group in setup.optimizer.param_groups for p in group["params"])
    metrics["parameters_total"] = sum(p.numel() for module in setup.modules for p in module.parameters())

    batches_timed, verdict = 0, None
    if data_batches > 0:
        data_rate, batches_timed = time_data(setup.real_loader(), data_batches)
        metrics["data_samples_per_second"] = data_rate
        verdict = bottleneck(model_rate, data_rate)

    commit, dirty = git_state()
    return {
        "schema": SCHEMA,
        "kind": "bench",
        "metrics": metrics,
        "config": config,
        "data": {
            "batch_size": setup.batch_size,
            "num_workers": config["data"].get("num_workers", 0),
            "fake_data": config["data"].get("fake_data"),
            "batches_timed": batches_timed,
        },
        "meta": {
            "variant": variant,
            "phase": phase,
            "bottleneck": verdict,
            "device": device.type,
            "device_name": runtime.device_name(device),
            "warmup": warmup,
            "steps": steps,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "git_commit": commit,
            "git_dirty": dirty,
            "time": started.isoformat(timespec="seconds"),
        },
    }


def summary(result: dict[str, Any]) -> str:
    """Returns six lines that say what a bench result measured, for people."""

    metrics, data, meta = result["metrics"], result["data"], result["meta"]
    name = meta["variant"] if meta["phase"] is None else f"{meta['variant']} [{meta['phase']}]"

    if "data_samples_per_second" in metrics:
        data_line = (
            f"{metrics['data_samples_per_second']:.0f} samples/s "
            f"(num_workers {data['num_workers']}, {data['batches_timed']} batches timed)"
        )
    else:
        data_line = "not measured (--data-batches 0)"

    if "peak_memory_mb" not in metrics:
        memory_line = f"not measured on {meta['device']}"
    elif meta["device"] == "mps":
        memory_line = f"{metrics['peak_memory_mb']:.0f} MB (MPS driver allocation after the timed steps)"
    else:
        memory_line = f"{metrics['peak_memory_mb']:.0f} MB peak"

    return "\n".join(
        [
            f"{name} on {meta['device']} ({meta['device_name']}), batch {data['batch_size']}, "
            f"{meta['warmup']} warmup + {meta['steps']} timed steps",
            f"model step  {metrics['model_step_ms_median']:.1f} ms median "
            f"(p10 {metrics['model_step_ms_p10']:.1f}, p90 {metrics['model_step_ms_p90']:.1f}), "
            f"{metrics['model_samples_per_second']:.0f} samples/s",
            f"data        {data_line}",
            f"memory      {memory_line}",
            f"parameters  {metrics['parameters_trainable'] / 1e6:.2f}M trainable, "
            f"{metrics['parameters_total'] / 1e6:.2f}M total",
            f"bottleneck  {meta['bottleneck'] or 'not decided (data not measured)'}",
        ]
    )


def write_result(result: dict[str, Any], path: pathlib.Path) -> None:
    """Writes result as indented JSON with a trailing newline, creating parent directories."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    """Reads the config and flags, runs the benchmark, prints a summary and writes the result if asked."""

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "config", help="Path to a YAML config, e.g. jepa_playground/variants/ijepa/configs/cifar10_IJEPA.yaml"
    )
    parser.add_argument(
        "overrides", nargs="*", help="config values to replace, as section.key=value, e.g. runtime.device=cpu"
    )
    parser.add_argument("--warmup", type=int, default=10, help="untimed model steps before timing (default 10)")
    parser.add_argument("--steps", type=int, default=30, help="timed model steps (default 30)")
    parser.add_argument(
        "--data-batches", type=int, default=20, help="data batches to time; 0 skips the data half (default 20)"
    )
    parser.add_argument("--phase", help="the V-JEPA 2 phase to measure, e.g. pretrain or cooldown")
    parser.add_argument("--out", type=pathlib.Path, help="write the result JSON here")
    # On Python 3.11, parse_args rejects overrides that follow a flag; this form accepts any order.
    args = parser.parse_intermixed_args()

    if args.warmup < 0 or args.data_batches < 0:
        parser.error("--warmup and --data-batches must be 0 or more.")
    if args.steps < 1:
        parser.error("--steps must be at least 1.")

    try:
        config = load_config(args.config, args.overrides)
        resolve_variant(config, args.phase)
        training_utils.pick_device(config["runtime"]["device"])
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    result = run_bench(config, args.phase, args.warmup, args.steps, args.data_batches)
    print(summary(result))
    if args.out is not None:
        write_result(result, args.out)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
