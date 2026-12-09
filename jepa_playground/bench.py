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
import math
import pathlib
import time
from collections.abc import Callable, Sequence, Sized
from typing import Any, NamedTuple, cast

import torch
from torch import nn
from torch.utils.data import DataLoader

from jepa_playground import configure_logging, run, runtime, variants
from jepa_playground.config import load_config
from jepa_playground.utils import training_utils

SKIPPED_BATCHES = 2  # worker start-up and first touch of the data
EMA_MOMENTUM = 0.996  # the target update costs the same at any momentum
CPU = torch.device("cpu")


class Setup(NamedTuple):
    """What bench needs from one variant, made by `make_setup`.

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

    Samples wrap around when the dataset is smaller than a batch. Fake Kinetics trains on 18 clips and the shipped
    batch is 32, so the loader itself, which drops a partial last batch, would yield nothing.

    Args:
        loader: a loader with a batch size and a map-style dataset.

    Returns:
        (batch, batch_size), the batch as the training loop receives it.
    """

    size = len(cast(Sized, loader.dataset))
    batch_size = cast(int, loader.batch_size)
    batch = loader.collate_fn([loader.dataset[i % size] for i in range(batch_size)])

    return batch, len(batch[0])


def set_peak_hyperparameters(optimizer: torch.optim.Optimizer, optimization: dict[str, Any]) -> None:
    """Sets the config's peak learning rate, and its weight decay on the groups that decay, once for all steps."""

    for group in optimizer.param_groups:
        group["lr"] = optimization["lr"]
        if group["decay"]:
            group["weight_decay"] = optimization["weight_decay"]


def to_device(batch: Any, device: torch.device) -> Any:
    """Returns batch with every tensor in it, however nested in lists and tuples, moved to device."""

    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, list | tuple):
        return type(batch)(to_device(item, device) for item in batch)
    return batch


def make_setup(config: dict[str, Any], phase: str | None, device: torch.device, settings: runtime.Settings) -> Setup:
    """Builds the config's variant on fake data and returns its training step on one fixed batch."""

    module = variants.train_module(config)
    model, optimizer, loader, *_ = module.build(with_fake_data(config), device, phase)
    batch, batch_size = fixed_batch(loader)
    batch = to_device(batch, device)
    set_peak_hyperparameters(optimizer, config["optimization"])
    runtime.compile_modules(settings, *model.children())
    # a model without a target encoder to move has no such method.
    update_target = getattr(model, "update_target_encoder", None)

    def step() -> None:  # mirrors the loop body of the variant's train script
        with runtime.autocast(device, settings):
            loss = module.training_step(model, batch, 0)["loss"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if update_target is not None:
            update_target(EMA_MOMENTUM)

    return Setup(step, batch_size, optimizer, (model,), lambda: module.build(config, CPU, phase)[2])


def resolve_variant(config: dict[str, Any], phase: str | None) -> str:
    """Returns the config's variant after checking that it is known and that phase fits the config.

    Args:
        config: a loaded config.
        phase: the phase to measure. Required for a config with `phases` (V-JEPA 2), refused for any other.

    Returns:
        The variant name, a key of variants.VARIANTS.

    Raises:
        ValueError: if the variant key is missing or unknown, or phase is missing, unwanted or unknown.
    """

    variants.train_module(config)
    variant = config["variant"]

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

    variant = resolve_variant(config, phase)
    device = training_utils.pick_device(config["runtime"]["device"])
    settings = runtime.setup(device, config["runtime"])
    meta = run.run_metadata(device, settings)
    setup = make_setup(config, phase, device, settings)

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

    return {
        "schema": run.SCHEMA,
        "kind": "bench",
        "metrics": metrics,
        "config": config,
        "data": {
            "batch_size": setup.batch_size,
            "num_workers": config["data"].get("num_workers", 0),
            "fake_data": config["data"].get("fake_data"),
            "batches_timed": batches_timed,
        },
        "meta": {"variant": variant, "phase": phase, "bottleneck": verdict, "warmup": warmup, "steps": steps, **meta},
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


def main() -> None:
    """Reads the config and flags, runs the benchmark, prints a summary and writes the result if asked."""

    configure_logging()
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
        run.write_result(result, args.out)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
