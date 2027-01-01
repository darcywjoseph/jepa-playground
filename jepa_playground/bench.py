"""Time a config's training step, its logging and its data pipeline separately.

Usage:
    jepa-playground bench <config.yaml> [section.key=value ...] [--phase NAME] [--out file.json]

Model step:
    The method's own training loop runs on fake data, and making a batch is not timed. Every fourth step has a new
    batch, because the time and memory of a step depend on the masks drawn for it. The first step on a batch can be
    slower and is left out. The model step is timed on one of the other three, which neither logs nor runs the
    diagnostics. A long run draws more masks, so it can need more memory.

Log step:
    The extra time of a step that logs, compared with the plain step after it, on the same batch. A p10 below 0 means
    the noise is larger than the cost.

Diagnostics:
    The extra time of a step that also runs the diagnostics, compared with the step before it that logs, on the same
    batch. Fake inputs are repeated up to the number a run measures if its data holds out enough.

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
from collections.abc import Iterator, Sized
from typing import Any, cast
from unittest import mock

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook
from torch.utils.data import DataLoader

from jepa_playground import configure_logging, run, runtime, training, variants
from jepa_playground.config import load_config

SKIPPED_BATCHES = 2  # of each worker: start-up and first touch of the data
CPU = torch.device("cpu")

logger = logging.getLogger(__name__)


class UntimedStep(Exception):
    """A method's train took an optimiser step outside the loop bench times."""


def draw_batch(loader: DataLoader) -> tuple[Any, int]:
    """Returns one batch made in this process from the loader's dataset and collator, and its size.

    Samples wrap around when the dataset is smaller than a batch. The loader itself, which drops a partial last batch,
    would yield nothing.

    Args:
        loader: a loader with a batch size and a map-style dataset.

    Returns:
        (batch, batch_size), the batch as the training loop receives it.
    """

    size = len(cast(Sized, loader.dataset))
    batch_size = cast(int, loader.batch_size)
    batch = loader.collate_fn([loader.dataset[i % size] for i in range(batch_size)])

    return batch, len(batch[0])


def check_phase(config: dict[str, Any], phase: str | None) -> None:
    """Raises ValueError unless phase is one of the config's phases that training runs, or None without any."""

    phases = config.get("phases")
    if phases is None and phase is not None:
        raise ValueError(f"--phase {phase} was given, but this config has no phases. Leave --phase out.")
    if phases is not None and phase not in phases:
        raise ValueError(f"This config trains in phases. Pass --phase with one of: {', '.join(phases)}.")
    if phase == "pretrain" and config.get("pretrain_checkpoint") is not None:
        raise ValueError(
            "pretrain_checkpoint is set, so training skips the pretrain phase. "
            "Pass pretrain_checkpoint=null to time it."
        )


def time_steps(
    config: dict[str, Any], phase: str | None, warmup: int, steps: int, device: torch.device
) -> tuple[np.ndarray, int, int | None]:
    """Runs the method's own train on fake data and times each step.

    Each group of 4 steps has a batch of its own: a plain step, one that logs, a plain one, and one that logs and also
    runs the diagnostics if the config has them on.

    A step lasts from the loop receiving the batch to the loop asking for the next one, with the device synchronised.

    Args:
        config: a loaded config; not changed.
        phase: the phase to time; the others run no step.
        warmup: untimed steps first, a multiple of 4.
        steps: timed steps of every kind together, a multiple of 4.
        device: the device the config trains on.

    Returns:
        (seconds [N, 4], a row per group; samples per step; peak memory in bytes over the timed steps, or None where
        the device cannot tell, see runtime.peak_memory_bytes).

    Raises:
        ValueError: if the method has no train that loops over training.steps.
    """

    train = variants.method(config).train
    total = warmup + steps
    measured_phase = phase
    seconds: list[float] = []
    batch_size, memory = 0, None

    def timed_steps(
        config: dict[str, Any],
        path: pathlib.Path,
        loader: DataLoader,
        parts: Any,
        device: torch.device,
        phase: str | None = None,
        end_epoch: Any = None,
    ) -> Iterator[tuple[int, int, Any]]:
        nonlocal batch_size, memory
        if phase != measured_phase:
            return
        untimed.remove()
        for step in range(1, total + 1):
            if step % 4 == 1:
                batch, batch_size = draw_batch(loader)
                batch = training.to_device(batch, device)
            runtime.synchronize(device)
            if step == warmup + 1:
                runtime.reset_peak_memory(device)
            start = time.perf_counter()
            yield 0, step, batch
            runtime.synchronize(device)
            seconds.append(time.perf_counter() - start)
        memory = runtime.peak_memory_bytes(device)

    def stop(*_: Any) -> None:
        raise UntimedStep

    config = copy.deepcopy(config)
    config["data"]["fake_data"] = True
    logs_config = config.setdefault("logging", {})
    diagnostics_every = None if logs_config.get("diagnostics_every") is None else 4
    logs_config.update(log_every=2, diagnostics_every=diagnostics_every, media_every=None)
    disabled = logging.root.manager.disable
    # train takes only a config, so patching is the only way into its loop. The real total_steps raises when the
    # dataset is smaller than a batch, and fake data can be. It is 1 more than total because the steps count from 1, and
    # a run's last step runs the diagnostics. Fake data can have fewer inputs than the diagnostics want, and then
    # `visualize.spread` repeats them.
    with (
        tempfile.TemporaryDirectory() as directory,
        mock.patch.multiple(
            training,
            steps=timed_steps,
            total_steps=lambda *_, **__: total + 1,
            collapse_count=lambda available, wanted: wanted,
        ),
        contextlib.suppress(UntimedStep),
        register_optimizer_step_pre_hook(stop) as untimed,
    ):
        config["run"]["dir"] = directory
        logging.disable(logging.WARNING)  # runtime.setup would repeat its warnings
        try:
            if train is not None:
                train(config)
        finally:
            logging.disable(disabled)

    if not seconds:
        raise ValueError(
            f"variant {config['variant']!r} has no train that loops over training.steps, so there is no step to time. "
            "Write its loop as `for epoch, step, batch in training.steps(...)`, as "
            "jepa_playground/variants/lejepa/train.py does."
        )
    return np.array(seconds[warmup:]).reshape(-1, 4), batch_size, memory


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
    config: dict[str, Any], phase: str | None = None, warmup: int = 12, steps: int = 32, data_batches: int = 20
) -> dict[str, Any]:
    """Measures the model step, a log step and the data pipeline of a config and returns a result.

    Args:
        config: a loaded config with a `variant` key. The device comes from runtime.device.
        phase: the V-JEPA 2 phase to measure; None for any other variant.
        warmup: untimed steps of the training loop before timing, rounded up to a multiple of 4.
        steps: timed steps of the training loop, rounded up to a multiple of 4; a quarter of them make each figure.
        data_batches: data batches to time; 0, or a loader too short to time, skips the data half and the bottleneck.

    Returns:
        {"schema", "kind": "bench", "metrics", "config", "data", "meta"}. metrics holds numbers only.
        The log-step ones are missing for a config without logging.log_every, and the diagnostics ones for one without
        logging.diagnostics_every or with it null.

    Raises:
        ValueError: if the variant is unknown, the phase is wrong or the method has no step to time.
    """

    check_phase(config, phase)
    warmup, steps = warmup + -warmup % 4, steps + -steps % 4
    variant = config["variant"]
    device = runtime.pick_device(config["runtime"]["device"])
    settings = runtime.setup(device, config["runtime"])
    meta = run.run_metadata(device, settings)
    # fake data reads nothing from disk.
    source = config if data_batches > 0 else {**config, "data": {**config["data"], "fake_data": True}}
    model, optimizer, loader, *_ = variants.method(config).build(source, CPU, phase)
    trainable = sum(p.numel() for group in optimizer.param_groups for p in group["params"])
    parameters = sum(p.numel() for p in model.parameters())
    data_rate, batches_timed = time_data(loader, data_batches) if data_batches > 0 else (None, 0)
    del model, optimizer, loader  # or the loader's workers run on beside the training loop

    seconds, batch_size, memory = time_steps(config, phase, warmup, steps, device)
    _, logged, plain, diagnosed = 1000 * seconds.T
    metrics: dict[str, float | int] = {}

    def spread(name: str, milliseconds: np.ndarray) -> float:
        p10, median, p90 = (float(value) for value in np.percentile(milliseconds, [10, 50, 90]))
        metrics.update({f"{name}_ms_median": median, f"{name}_ms_p10": p10, f"{name}_ms_p90": p90})
        return median

    per_step = spread("model_step", plain)
    metrics["model_samples_per_second"] = model_rate = batch_size / (per_step / 1000)
    if memory is not None:
        metrics["peak_memory_mb"] = memory / 2**20
    metrics.update(parameters_trainable=trainable, parameters_total=parameters)

    logs_config, added = config.get("logging", {}), {}
    if "log_every" in logs_config:
        added["log_step"] = spread("log_step_extra", logged - plain) / logs_config["log_every"]
    if logs_config.get("diagnostics_every") is not None:
        added["diagnostics"] = spread("diagnostics_extra", diagnosed - logged) / logs_config["diagnostics_every"]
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
            f"(p10 {metrics['log_step_extra_ms_p10']:+.1f}, p90 {metrics['log_step_extra_ms_p90']:+.1f}), "
            f"{metrics['log_step_share']:.2%} of training at log_every {result['config']['logging']['log_every']}"
        )
    else:
        log_line = "not measured (the config has no logging.log_every)"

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
            f"{meta['warmup']} warmup + {meta['steps']} timed steps, {meta['steps'] // 4} for each figure",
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
    parser.add_argument(
        "--warmup", type=int, default=12, help="untimed steps before timing, rounded up to a multiple of 4 (default 12)"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=32,
        help="timed steps, rounded up to a multiple of 4; each figure comes from a quarter of them (default 32)",
    )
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
        check_phase(config, args.phase)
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
