"""Time a config's training step, its logging and its data pipeline separately.

Usage:
    jepa-playground bench <config.yaml> [section.key=value ...] [--phase NAME] [--out file.json]

Model step:
    One fixed batch of fake data, reused for every step, so no data loading is timed.

Log step:
    The extra time of a step that logs. The method's own training loop runs on the fixed batch, logging every second
    step, and each log step is compared with the plain step after it. A p10 below 0 means the noise is larger than
    the cost.

Diagnostics:
    The extra time of a step that also runs the diagnostics. Every second log step does, and each is compared with
    the log step after it. Fake inputs are repeated up to the number a run measures if its data holds out enough.

    The shares of training assume the config's logging.log_every and logging.diagnostics_every. They leave out
    waiting for data, checkpoints, the kNN check and the images of logging.media_every. What the diagnostics measure,
    and so their cost, is set by logging.diagnostics.

Data:
    The loader as configured, with no model. `--data-batches 0` skips it.

The bottleneck is whichever half delivers fewer samples per second.
"""

import argparse
import contextlib
import copy
import logging
import pathlib
import tempfile
import time
from collections.abc import Callable, Iterator, Sized
from typing import Any, NamedTuple, cast
from unittest import mock

import numpy as np
import torch
from torch import nn
from torch.optim.optimizer import register_optimizer_step_pre_hook
from torch.utils.data import DataLoader

from jepa_playground import configure_logging, run, runtime, training, variants
from jepa_playground.config import load_config

SKIPPED_BATCHES = 2  # of each worker: start-up and first touch of the data
EMA_MOMENTUM = 0.996  # the target update costs the same at any momentum
CPU = torch.device("cpu")

logger = logging.getLogger(__name__)


class UntimedStep(Exception):
    """A method's train took an optimiser step outside the loop bench times."""


class Setup(NamedTuple):
    """What bench needs from one variant, made by `make_setup`.

    Attributes:
        step: runs one training step on the fixed batch, as the variant's training loop does.
        batch_size: samples per step (for V-JEPA 2-AC, episodes).
        optimizer: the optimiser the step uses; its parameters are the trainable ones.
        model: the model the step trains, for the total parameter count.
        real_loader: builds the loader exactly as configured, real data included. Called only for the data half.
    """

    step: Callable[[], None]
    batch_size: int
    optimizer: torch.optim.Optimizer
    model: nn.Module
    real_loader: Callable[[], DataLoader]


def fixed_batch(loader: DataLoader) -> tuple[Any, int]:
    """Returns one batch made in this process from the loader's dataset and collator, and its size.

    Samples wrap around when the dataset is smaller than a batch. Fake Kinetics trains on 17 clips and the shipped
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


def make_setup(config: dict[str, Any], phase: str | None, device: torch.device, settings: runtime.Settings) -> Setup:
    """Builds the config's variant on fake data and returns its training step on one fixed batch."""

    module = variants.method(config)
    fake = {**config, "data": {**config["data"], "fake_data": True}}  # building it reads nothing from disk.
    model, optimizer, loader, *_ = module.build(fake, device, phase)
    batch, batch_size = fixed_batch(loader)
    batch = training.to_device(batch, device)
    training.set_lr_and_weight_decay(optimizer, config["optimization"]["lr"], config["optimization"]["weight_decay"])
    runtime.compile_modules(settings, *model.children())
    # a model without a target encoder to move has no such method.
    update_target = getattr(model, "update_target_encoder", None)

    grad_clip = config["optimization"].get("grad_clip")

    def step() -> None:  # mirrors the loop body of the variant's train script
        training.optimize(model, optimizer, module.training_step, batch, 0, device, settings, grad_clip)
        if update_target is not None:
            update_target(EMA_MOMENTUM)

    return Setup(step, batch_size, optimizer, model, lambda: module.build(config, CPU, phase)[2])


def resolve_variant(config: dict[str, Any], phase: str | None) -> str:
    """Returns the config's variant after checking that it is known and that phase fits the config.

    Args:
        config: a loaded config.
        phase: the phase to measure. Required for a config with `phases` (V-JEPA 2), refused for any other.

    Returns:
        The variant name, one variants.method knows.

    Raises:
        ValueError: if the variant key is missing or unknown, or phase is missing, unwanted or unknown.
    """

    variants.method(config)
    variant = config["variant"]

    phases = config.get("phases")
    if phases is None and phase is not None:
        raise ValueError(f"--phase {phase} was given, but this {variant} config has no phases. Leave --phase out.")
    if phases is not None and phase is None:
        raise ValueError(f"This {variant} config trains in phases. Pass --phase with one of: {', '.join(phases)}.")
    if phases is not None and phase not in phases:
        raise ValueError(f"--phase {phase} is not in the config. Phases: {', '.join(phases)}.")

    return variant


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


def time_log_steps(
    config: dict[str, Any], phase: str | None, warmup: int, steps: int, device: torch.device
) -> tuple[list[float], list[float], list[float]] | None:
    """Runs the method's own train on one fixed batch of fake data and times each step.

    Every second step logs, and every second one of those also runs the diagnostics.

    A step lasts from the loop receiving the batch to the loop asking for the next one, with the device synchronised.

    Args:
        config: a loaded config; not changed.
        phase: the phase to time; the others run no step.
        warmup: untimed steps first, rounded up to a multiple of 4.
        steps: timed steps of every kind together, rounded up to a multiple of 4.
        device: the device the config trains on.

    Returns:
        (seconds of each step that logs and runs the diagnostics, of the log step after it, of the plain step after
        that), or None if there is no train or logging.log_every, train skips the phase, or its loop is not over
        training.steps.
    """

    train = variants.method(config).train
    if train is None or "log_every" not in config.get("logging", {}):
        return None

    warmup += -warmup % 4
    total = warmup + steps + -steps % 4
    measured_phase = phase
    seconds: list[float] = []

    def timed_steps(
        config: dict[str, Any],
        path: pathlib.Path,
        loader: DataLoader,
        parts: Any,
        device: torch.device,
        phase: str | None = None,
        end_epoch: Any = None,
    ) -> Iterator[tuple[int, int, Any]]:
        if phase != measured_phase:
            return
        untimed.remove()
        batch = training.to_device(fixed_batch(loader)[0], device)
        for step in range(total):
            runtime.synchronize(device)
            start = time.perf_counter()
            yield 0, step, batch
            runtime.synchronize(device)
            seconds.append(time.perf_counter() - start)

    def stop(*_: Any) -> None:
        raise UntimedStep

    held_out_inputs = training.held_out_inputs

    def enough_inputs(config: dict[str, Any], load_split: Any, count: int, phase: str | None = None) -> torch.Tensor:
        found = held_out_inputs(config, load_split, count, phase)
        return found[torch.arange(count) % len(found)]

    config = copy.deepcopy(config)
    config["data"]["fake_data"] = True
    config["logging"].update(log_every=2, diagnostics_every=4, media_every=None)
    disabled = logging.root.manager.disable
    # train takes only a config, so patching is the only way into its loop. The real total_steps raises when the
    # dataset is smaller than a batch, and fake data can be. The extra step is never run: a run's last step runs the
    # diagnostics, and here it would be one of the plain ones.
    with (
        tempfile.TemporaryDirectory() as directory,
        mock.patch.multiple(
            training, steps=timed_steps, total_steps=lambda *_, **__: total + 1, held_out_inputs=enough_inputs
        ),
        contextlib.suppress(UntimedStep),
        register_optimizer_step_pre_hook(stop) as untimed,
    ):
        config["run"]["dir"] = directory
        logging.disable(logging.WARNING)  # runtime.setup would repeat its warnings
        try:
            train(config)
        finally:
            logging.disable(disabled)

    timed = seconds[warmup:]
    return (timed[::4], timed[2::4], timed[3::4]) if timed else None


def time_data(loader: DataLoader, batches: int) -> tuple[float | None, int]:
    """Times the loader alone: skips SKIPPED_BATCHES batches of each worker, then times up to batches batches.

    Workers finish their batches at about the same time, so only whole rounds of one batch per worker are timed.

    Args:
        loader: the loader to time. Nothing it yields is moved to a device.
        batches: batches to time, at least 1, rounded up to a multiple of the workers. Fewer are timed if the loader
            runs out.

    Returns:
        (samples per second over the timed batches, number of batches timed), or (None, 0) and a warning if the loader
        has too few batches to time a round.
    """

    workers = max(1, loader.num_workers)
    skipped = SKIPPED_BATCHES * workers
    available = len(loader) - skipped
    if available < workers:
        logger.warning(
            f"The data loader is not timed: it has {len(loader)} batches of {loader.batch_size}, and timing needs "
            f"at least {skipped + workers} with data.num_workers {loader.num_workers} "
            f"({skipped} are skipped as start-up). "
            "Use a smaller data.batch_size, fewer workers or more data."
        )
        return None, 0
    timed = min(batches + -batches % workers, available - available % workers)

    iterator = iter(loader)
    for _ in range(skipped):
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
    """Measures the model step, a log step and the data pipeline of a config and returns a result.

    Args:
        config: a loaded config with a `variant` key. The device comes from runtime.device.
        phase: the V-JEPA 2 phase to measure; None for any other variant.
        warmup: untimed steps before timing, of the model step and of the training loop.
        steps: timed steps of each; half of the loop's log and a quarter also run the diagnostics.
        data_batches: data batches to time; 0, or a loader too short to time, skips the data half and the bottleneck.

    Returns:
        {"schema", "kind": "bench", "metrics", "config", "data", "meta"}. metrics holds numbers only.
        The log-step and diagnostics ones are missing when time_log_steps returns None, and the diagnostics ones
        for a config without logging.diagnostics_every or with it null.

    Raises:
        ValueError: if the variant or phase is wrong (see resolve_variant).
    """

    variant = resolve_variant(config, phase)
    device = runtime.pick_device(config["runtime"]["device"])
    settings = runtime.setup(device, config["runtime"])
    meta = run.run_metadata(device, settings)
    setup = make_setup(config, phase, device, settings)
    # before the model, so that a dataset that is missing stops the benchmark at once.
    data_rate, batches_timed = time_data(setup.real_loader(), data_batches) if data_batches > 0 else (None, 0)

    seconds, memory = time_model_steps(setup.step, warmup, steps, device)
    milliseconds = [1000 * s for s in seconds]
    p10, median, p90 = (float(value) for value in np.percentile(milliseconds, [10, 50, 90]))
    model_rate = setup.batch_size / (median / 1000)

    metrics: dict[str, float | int] = {
        "model_step_ms_median": median,
        "model_step_ms_p10": p10,
        "model_step_ms_p90": p90,
        "model_samples_per_second": model_rate,
    }
    if memory is not None:
        metrics["peak_memory_mb"] = memory / 2**20
    metrics["parameters_trainable"] = sum(p.numel() for group in setup.optimizer.param_groups for p in group["params"])
    metrics["parameters_total"] = sum(p.numel() for p in setup.model.parameters())

    batch_size = setup.batch_size
    del setup  # or its model stays in memory beside the training loop's

    timed = time_log_steps(config, phase, warmup, steps, device)
    if timed is not None:
        diagnosed, logged, plain = (1000 * np.array(part) for part in timed)
        metrics["loop_step_ms_median"] = per_step = float(np.median(plain))
        extras = {"log_step": (logged - plain, config["logging"]["log_every"])}
        if config["logging"].get("diagnostics_every") is not None:
            extras["diagnostics"] = (diagnosed - logged, config["logging"]["diagnostics_every"])
        added = {}
        for name, (extra, every) in extras.items():
            p10, median, p90 = (float(value) for value in np.percentile(extra, [10, 50, 90]))
            metrics[f"{name}_extra_ms_median"] = median
            metrics[f"{name}_extra_ms_p10"] = p10
            metrics[f"{name}_extra_ms_p90"] = p90
            added[name] = median / every
        for name, extra in added.items():
            metrics[f"{name}_share"] = extra / (per_step + sum(added.values()))

    verdict = None
    if data_rate is not None:
        metrics["data_samples_per_second"] = data_rate
        verdict = "data" if data_rate < model_rate else "model"

    return {
        "schema": run.SCHEMA,
        "kind": "bench",
        "metrics": metrics,
        "config": config,
        "data": {
            "batch_size": batch_size,
            "num_workers": config["data"].get("num_workers", 0),
            "fake_data": config["data"].get("fake_data"),
            "batches_timed": batches_timed,
        },
        "meta": {"variant": variant, "phase": phase, "bottleneck": verdict, "warmup": warmup, "steps": steps, **meta},
    }


def summary(result: dict[str, Any]) -> str:
    """Returns eight lines that say what a bench result measured, for people."""

    metrics, data, meta = result["metrics"], result["data"], result["meta"]
    name = meta["variant"] if meta["phase"] is None else f"{meta['variant']} [{meta['phase']}]"

    if "log_step_share" in metrics:
        log_line = (
            f"{metrics['log_step_extra_ms_median']:+.1f} ms median "
            f"(p10 {metrics['log_step_extra_ms_p10']:+.1f}, p90 {metrics['log_step_extra_ms_p90']:+.1f}) "
            f"on a {metrics['loop_step_ms_median']:.1f} ms step of the training loop, "
            f"{metrics['log_step_share']:.2%} of training at log_every {result['config']['logging']['log_every']}"
        )
    elif meta["phase"] == "pretrain" and result["config"].get("pretrain_checkpoint") is not None:
        log_line = "not measured (pretrain_checkpoint is set, so training skips the pretrain phase)"
    else:
        log_line = "not measured (it needs logging.log_every in the config and a train that loops over training.steps)"

    if "diagnostics_share" in metrics:
        logs_config = result["config"]["logging"]
        diagnostics_line = (
            f"{metrics['diagnostics_extra_ms_median']:+.1f} ms median "
            f"(p10 {metrics['diagnostics_extra_ms_p10']:+.1f}, p90 {metrics['diagnostics_extra_ms_p90']:+.1f}), "
            f"{metrics['diagnostics_share']:.2%} of training at diagnostics_every {logs_config['diagnostics_every']}, "
            f"level {logs_config['diagnostics']}"
        )
    else:
        diagnostics_line = "not measured"

    if "data_samples_per_second" in metrics:
        data_line = (
            f"{metrics['data_samples_per_second']:.0f} samples/s "
            f"(num_workers {data['num_workers']}, {data['batches_timed']} batches timed)"
        )
    else:
        data_line = "not measured (--data-batches 0, or a loader too short to time)"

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
            f"log step    {log_line}",
            f"diagnostics {diagnostics_line}",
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
    parser.add_argument("config", help="a YAML config file, or the name of a shipped config, e.g. ijepa/cifar10_IJEPA")
    parser.add_argument(
        "overrides", nargs="*", help="config values to replace, as section.key=value, e.g. runtime.device=cpu"
    )
    parser.add_argument("--warmup", type=int, default=10, help="untimed steps before timing (default 10)")
    parser.add_argument("--steps", type=int, default=30, help="timed model steps, and training loop steps (default 30)")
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
        training.resolve(config)
        resolve_variant(config, args.phase)
        training.check(config, args.overrides)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    try:
        result = run_bench(config, args.phase, args.warmup, args.steps, args.data_batches)
    # a dataset missing, an extra not installed, or a NaN loss
    except (ImportError, OSError, ValueError, training.NonFiniteLoss) as error:
        parser.error(str(error))
    print(summary(result))
    if args.out is not None:
        run.write_result(result, args.out)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
