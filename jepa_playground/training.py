"""The parts of a training loop every method shares: the run, its epochs, optimiser step, kNN check and checkpoints."""

import argparse
import contextlib
import functools
import logging
import math
import pathlib
from collections.abc import Callable, Iterator, Mapping, Sequence, Sized
from typing import Any, Protocol, cast

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from jepa_playground import components, configure_logging, run, runtime, variants, views
from jepa_playground.config import load_config
from jepa_playground.data import SPLITS, Labelled
from jepa_playground.eval import diagnostics, online, visualize

logger = logging.getLogger(__name__)


class Stateful(Protocol):
    """What a checkpoint holds the state of: a module, an optimiser or an online probe."""

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any], /) -> Any: ...


class TooLittleData(ValueError):
    """The training data does not fill one batch."""


class NonFiniteLoss(ArithmeticError):
    """A training step's loss, or the weights an epoch leaves, are NaN or infinite."""


def check(config: dict[str, Any], overrides: Sequence[str] = (), resume: bool = False) -> None:
    """Raises, in one line, for a setting that cannot work.

    Checked in order: the parts the config names, run.seed, logging, runtime, with resume a run that differs from the
    config (see `run.check_resume`), then what the config's method refuses.

    Raises:
        ValueError: for any of these but a device this machine does not have.
        RuntimeError: if runtime.device is not available here.
    """

    method = variants.method(config)
    components.check(config, overrides)
    run.check_seed(config["run"]["seed"])
    check_logging(config)
    runtime.check(config["runtime"])
    runtime.pick_device(config["runtime"]["device"])
    if resume:
        run.check_resume(config)
    method.check(config)


def check_logging(config: dict[str, Any]) -> None:
    """Raises ValueError, in one line, for an interval that is neither at least 1 nor null or an unknown level."""

    for key, made in (("diagnostics_every", "diagnostics"), ("snapshot_every", "snapshots")):
        every = config.get("logging", {}).get(key)
        if every is not None and every < 1:
            raise ValueError(f"logging.{key} is {every}. Set it to 1 or more, or to null for no {made}.")
    level = config.get("logging", {}).get("diagnostics", "basic")
    if level not in ("basic", "full"):
        raise ValueError(f"logging.diagnostics is {level!r}. Set it to basic or full.")


def resolve(config: dict[str, Any]) -> None:
    """Sets, in place, what the config takes from elsewhere: its method's `resolve` and the defaults of its parts.

    Raises:
        ValueError: if the method cannot read its settings, or the view maker or one of its defaults cannot be used.
    """

    variants.method(config).resolve(config)
    components.record_defaults(config)


def read_config(path: str, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """Returns the config that training path with overrides uses: loaded, resolved by its method and checked.

    Raises:
        OSError: if there is no such config.
        ValueError: for a setting `load_config` or `check` refuses, or a method that has no train(config).
        RuntimeError: if runtime.device is not available here.
    """

    config = load_config(path, overrides)
    resolve(config)
    check(config, overrides, resume=True)
    if variants.method(config).train is None:
        raise ValueError(f"variant {config['variant']!r} registers no train(config), so there is nothing to run.")
    return config


def main(description: str | None = "Trains the method the config's variant key names.") -> None:
    """Reads a config and its overrides from the command line, checks them, trains and prints where it saved.

    A config that cannot be read or a setting `check` refuses stops the command with one line before the run
    directory is made. So does an error of the method's `errors` while it trains.

    Args:
        description: what --help shows; a train module run with `python -m` gives its docstring.
    """

    configure_logging()
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="a YAML config file, or the name of a shipped config, e.g. ijepa/cifar10_IJEPA")
    parser.add_argument(
        "overrides", nargs="*", help="config values to replace, as section.key=value, e.g. optimization.lr=3e-4"
    )
    args = parser.parse_args()

    try:
        config = read_config(args.config, args.overrides)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    method = variants.method(config)
    assert method.train is not None
    errors: tuple[type[Exception], ...] = (
        FileExistsError,
        FileNotFoundError,
        TooLittleData,
        NonFiniteLoss,
        *method.errors,
    )
    try:
        method.train(config)
    except errors as error:
        parser.error(str(error))
    print(f"saved {run.run_dir(config) / 'ckpt.pt'}")


def start(config: dict[str, Any]) -> tuple[torch.device, runtime.Settings, pathlib.Path]:
    """Returns the device, the runtime settings in effect and the run directory, started or resumed.

    Also shows the run's progress lines, as `configure_logging` does, and records the defaults of the config's
    parts in config, for a train called from Python.
    """

    configure_logging()
    components.record_defaults(config)
    check_logging(config)
    device = runtime.pick_device(config["runtime"]["device"])
    settings = runtime.setup(device, config["runtime"])
    kind = "image" if variants.method(config).load_world_model is None else "world"
    return device, settings, run.start_run(config, device, settings, kind)


class SeededItems(Dataset):
    """A dataset read by (index, seed): item index, drawn after seeding from seed. A plain index draws unseeded.

    What a worker drew before does not reach the item, so workers kept across epochs still resume exactly.
    """

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(cast(Sized, self.dataset))

    def __getitem__(self, key: int | tuple[int, int]) -> Any:
        if isinstance(key, tuple):
            key, seed = key
            run.seed_everything(seed)
        return self.dataset[key]


class SeededShuffle(Sampler[tuple[int, int]]):
    """Yields every index once in a random order, each with a seed for `SeededItems`, drawn from torch's generator."""

    def __init__(self, size: int) -> None:
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __iter__(self) -> Iterator[tuple[int, int]]:
        seeds = torch.randint(2**31, (self.size,))
        return iter(zip(torch.randperm(self.size).tolist(), seeds.tolist(), strict=True))


def train_loader(
    dataset: Dataset,
    data_config: dict[str, Any],
    collate_fn: Callable[[list], Any] | None = None,
    start_method: str | None = None,
) -> DataLoader:
    """Returns the shuffled loader a method trains on, of data.batch_size and without the last short batch.

    With data.num_workers above 0 the workers live for the whole run, and each item is drawn from its own seed. They
    are started with start_method ("fork", "spawn" or "forkserver"), the platform's own when omitted.
    """

    batch_size, num_workers = data_config["batch_size"], data_config.get("num_workers", 0)
    if num_workers == 0:
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, collate_fn=collate_fn)
    return DataLoader(
        SeededItems(dataset),
        batch_size=batch_size,
        sampler=SeededShuffle(len(cast(Sized, dataset))),
        drop_last=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        persistent_workers=True,
        multiprocessing_context=start_method,
        # the loader seeds its workers from this, not from torch's generator, whose draws an epoch must repeat.
        generator=torch.Generator(),
    )


def total_steps(config: dict[str, Any], loader: DataLoader, phase: str | None = None) -> int:
    """Returns the epochs of the loader that optimization, or the phase, trains for, capped at its max_steps.

    Raises:
        TooLittleData: if the loader has no batch, as when it drops a last batch that is its only one.
    """

    section = config["optimization"] if phase is None else config["phases"][phase]
    if len(loader) == 0:
        raise TooLittleData(
            f"The training data has {len(cast(Sized, loader.dataset))} samples, which is less than one batch of "
            f"{loader.batch_size}, so there is nothing to train on. Lower the batch size or add data."
        )
    steps = section["epochs"] * len(loader)
    return steps if section["max_steps"] is None else min(steps, section["max_steps"])


def steps(
    config: dict[str, Any],
    path: pathlib.Path,
    loader: DataLoader,
    parts: Mapping[str, Stateful],
    device: torch.device,
    phase: str | None = None,
    end_epoch: Callable[[int, int], None] | None = None,
) -> Iterator[tuple[int, int, Any]]:
    """Yields (epoch, step, batch on device) from where the run's checkpoint left off to `total_steps`.

    Each epoch is seeded from run.seed, the phase and the epoch. After it, end_epoch(epoch, next step) runs and the
    state of each part is saved under its key with the epoch, the next step, the phase and the config, as `ckpt.pt`,
    or `ckpt-<phase>.pt` for a phase before the last. A resume loads the parts from that checkpoint first.

    Every logging.snapshot_every epochs, and after the last step, the modules among parts are also saved as a snapshot.
    """

    section = config["optimization"] if phase is None else config["phases"][phase]
    total, prefix = total_steps(config, loader, phase), "" if phase is None else f"[{phase}] "
    name = "ckpt.pt" if phase == variants.final_phase(config) else f"ckpt-{phase}.pt"
    snapshot_every = config.get("logging", {}).get("snapshot_every")
    first_epoch, step = 0, 0
    state = run.load_checkpoint(path, name)
    if state is not None:
        for key, part in parts.items():
            part.load_state_dict(state[key])
            if isinstance(part, torch.optim.Optimizer) and "fused" in part.defaults:
                # the checkpoint holds the fused setting of the device it was saved on. Use this device's.
                for group in part.param_groups:
                    group["fused"] = part.defaults["fused"]
        first_epoch, step = state["epoch"] + 1, state["step"]
    if step >= total or first_epoch >= section["epochs"]:
        logger.info(f"{prefix}already finished, nothing to run")

    for epoch in range(first_epoch, section["epochs"]):
        if step >= total:
            break
        run.seed_epoch(config["run"]["seed"], epoch, phase or "")
        for batch in loader:
            if step >= total:
                break
            yield epoch, step, to_device(batch, device)
            step += 1
        state = {key: part.state_dict() for key, part in parts.items()}
        # a gradient that is not finite leaves weights that are not, and the checkpoint before them is the one to keep.
        weights = (value for part in state.values() for value in part.values() if isinstance(value, torch.Tensor))
        if not all(value.isfinite().all() for value in weights):
            raise NonFiniteLoss(f"the weights are not finite after epoch {epoch}, so training stopped.")
        if end_epoch is not None:
            end_epoch(epoch, step)
        position = {"epoch": epoch, "step": step, **({} if phase is None else {"phase": phase})}
        # before the checkpoint, so a run stopped between the two saves this snapshot again when it resumes.
        if snapshot_every is not None and ((epoch + 1) % snapshot_every == 0 or step >= total):
            modules = {key: state[key] for key, part in parts.items() if isinstance(part, nn.Module)}
            run.save_snapshot(path, {**modules, **position})
        run.save_checkpoint(path, {**state, **position, "config": config}, name)


def finished(config: dict[str, Any]) -> bool:
    """Returns whether the config's run has saved the checkpoint of its last step."""

    file = run.run_dir(config) / "ckpt.pt"
    if not file.is_file():
        return False
    phase = variants.final_phase(config)
    section = config["optimization"] if phase is None else config["phases"][phase]
    state = torch.load(file, map_location="cpu", mmap=True)
    at_max_steps = section["max_steps"] is not None and state["step"] >= section["max_steps"]
    return at_max_steps or state["epoch"] + 1 >= section["epochs"]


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


def build_optimizer(
    device: torch.device, *modules: nn.Module, decay_biases_and_norms: bool = False
) -> torch.optim.AdamW:
    """Returns AdamW over the modules' parameters; its learning rate and weight decay are set by the training loop.

    Args:
        device: where the modules live.
        *modules: The modules to train.
        decay_biases_and_norms: apply weight decay to every parameter, not only to the weight matrices.
    """

    if decay_biases_and_norms:
        groups = [{"params": [param for module in modules for param in module.parameters()], "decay": True}]
    else:
        groups = sort_parameter_groups(*modules)
    return torch.optim.AdamW(groups, **runtime.adamw_options(device))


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


def warmup_hold_decay_schedule(
    step: int, total_steps: int, warmup_steps: int, decay_steps: int, start: float, peak: float, end: float
) -> float:
    """Returns a value that rises in a line to peak, holds it, then falls in a line to end, as V-JEPA 2-AC trains.

    Args:
        step: Current optimizer step. begins at 0.
        total_steps: Total optimizer steps in training.
        warmup_steps: Steps spent rising from start.
        decay_steps: Steps spent falling at the end of the run.
        start: Value at step 0.
        peak: Value held between the warmup and the decay.
        end: Value at step == total_steps.

    Returns:
        The value for this step.
    """

    if step < warmup_steps:
        return start + step / warmup_steps * (peak - start)
    progress = min(max(step - (total_steps - decay_steps), 0) / max(decay_steps, 1), 1.0)  # 0 until the decay

    return peak + progress * (end - peak)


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


def masked_schedule(
    optimizer: torch.optim.Optimizer, section: dict, total_steps: int, warmup_steps: int
) -> Callable[[int], tuple[float, float, float]]:
    """Returns the schedule that I-JEPA and V-JEPA give `train_masked`.

    It is `set_cosine_schedule`, with the momentum of the target encoder going in a line between the two of ema.
    """

    def schedule(step: int) -> tuple[float, float, float]:
        learning_rate, weight_decay = set_cosine_schedule(optimizer, section, step, total_steps, warmup_steps)
        return learning_rate, weight_decay, linear_schedule(step, total_steps, *section["ema"])

    return schedule


def set_lr_and_weight_decay(optimizer: torch.optim.Optimizer, learning_rate: float, weight_decay: float) -> None:
    """Sets the learning rate on every parameter group and the weight decay on the groups marked "decay"."""

    for group in optimizer.param_groups:
        group["lr"] = learning_rate
        if group["decay"]:
            group["weight_decay"] = weight_decay


def to_device(batch: Any, device: torch.device) -> Any:
    """Returns batch with every tensor in it, however nested in lists, tuples and dicts, moved to device."""

    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, Mapping):
        return {key: to_device(value, device) for key, value in batch.items()}
    if isinstance(batch, list | tuple):
        items = [to_device(item, device) for item in batch]
        return type(batch)(*items) if hasattr(batch, "_fields") else type(batch)(items)
    return batch


def optimize(
    model: Any,
    optimizer: torch.optim.Optimizer,
    training_step: Callable[[Any, Any, int], dict[str, torch.Tensor]],
    batch: Any,
    step: int,
    device: torch.device,
    settings: runtime.Settings,
    grad_clip: float | None = None,
    signals: dict[str, float] | None = None,
    full: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Runs the method's training_step under the run's autocast and takes one optimiser step on its "loss".

    Args:
        grad_clip: the largest norm of all of model's gradients together; None leaves them as they are.
        signals: filled with `diagnostics.gradient_norms`, taken before the clipping, and `diagnostics.target_metrics`
            of this step. The model then needs `trained_parts` and `comparison`. None measures neither.
        full: also fill signals with the gradient norms of each block and of each term of the loss. For a compiled
            model those of the terms come from an uncompiled forward pass of their own, which may draw other dropout.

    Returns:
        (the loss, the other terms training_step returned).

    Raises:
        NonFiniteLoss: if the loss is NaN or infinite. The optimiser does not step on it.
    """

    if signals is not None and full and settings.compile:
        # a compiled module allows one backward pass. This comes first, so that the step's own forward pass is the last
        # one seen by the hooks and by model.comparison.
        with diagnostics.state_kept(model, device), torch.compiler.set_stance("force_eager"):
            with runtime.autocast(device, settings):
                terms = training_step(model, batch, step)
            loss = terms.pop("loss")
            signals.update(diagnostics.loss_term_gradient_norms(loss, terms, model.trained_parts()))
        del loss, terms  # and with them the graph, before the step makes its own

    with runtime.autocast(device, settings):
        terms = training_step(model, batch, step)
    loss = terms.pop("loss")
    if not loss.isfinite():
        # MPS reports a full GPU on stderr and carries on with garbage, which first shows as a loss like this one.
        hint = " On MPS this follows the GPU running out of memory: lower data.batch_size." * (device.type == "mps")
        raise NonFiniteLoss(f"the loss is {loss.item()} at step {step}, so training stopped.{hint}")
    optimizer.zero_grad()
    if signals is not None and full and not settings.compile:
        signals.update(diagnostics.loss_term_gradient_norms(loss, terms, model.trained_parts()))
    loss.backward()
    if signals is not None:
        signals.update(diagnostics.gradient_norms(model.trained_parts()))
        if full:
            signals.update(diagnostics.gradient_norms(diagnostics.blocks(model.trained_parts())))
        signals.update(diagnostics.target_metrics(model.comparison))
    if grad_clip is not None:
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return loss, terms


def _log(path: pathlib.Path, phase: str | None, line: str, record: dict[str, Any]) -> None:
    """Logs line and the metrics record, both starting with the phase if there is one."""

    logger.info(line if phase is None else f"[{phase}] {line}")
    run.log(path, record if phase is None else {"phase": phase, **record})


def log_step(
    path: pathlib.Path,
    epoch: int,
    step: int,
    loss: torch.Tensor,
    learning_rate: float,
    terms: dict[str, torch.Tensor],
    weight_decay: float | None = None,
    phase: str | None = None,
) -> None:
    """Logs a step's loss, learning rate and terms as a line and as a metrics record.

    Args:
        terms: every other value to log, such as the loss's parts or the online probe's loss and accuracy.
        weight_decay: logged only if given.
    """

    values = {name: value.item() for name, value in terms.items()}
    loss_value = loss.item()
    decay = "" if weight_decay is None else f" wd {weight_decay:.3f}"
    line = f"epoch {epoch} step {step} loss {loss_value:.4f} lr {learning_rate:.2e}{decay}"
    line += "".join(f" {name} {value:.4f}" for name, value in values.items())
    record = {"step": step, "epoch": epoch, "loss": loss_value, "lr": learning_rate}
    if weight_decay is not None:
        record["wd"] = weight_decay
    _log(path, phase, line, {**record, **values})


def diagnostics_due(logs_config: dict[str, Any], step: int, total_steps: int) -> bool:
    """Returns whether to run the diagnostics at step: every diagnostics_every steps and at the last, never if null."""

    every = logs_config["diagnostics_every"]
    return every is not None and (step % every == 0 or step == total_steps - 1)


def log_diagnostics(
    path: pathlib.Path,
    epoch: int,
    step: int,
    metrics: dict[str, float],
    phase: str | None = None,
    pooled: dict[str, torch.Tensor] | None = None,
) -> None:
    """Logs what the functions of `diagnostics` measured at a step as a line and as a metrics record of its own.

    Args:
        pooled: features to log the spectrum of as an image, by prefix, as `diagnostics.collapse_metrics` fills it.
    """

    values = "".join(f" {name} {value:.4g}" for name, value in metrics.items())
    _log(path, phase, f"epoch {epoch} step {step}{values}", {"step": step, "epoch": epoch, **metrics})
    for name, features in (pooled or {}).items():
        folder = "" if phase is None else f"{phase}/"
        visualize.log_spectrum(path, step, features, f"{folder}held_out_{name}spectrum")


def knn(
    config: dict[str, Any],
    model: nn.Module,
    load_split: Callable[[dict[str, Any], str, str | None], Labelled],
    batch_size: int,
    device: torch.device,
    path: pathlib.Path,
    epoch: int,
    step: int,
    phase: str | None = None,
) -> None:
    """After every eval.knn_every epochs, logs the kNN test accuracy of model's features as of the last step trained.

    Args:
        load_split: the method's `load_split`.
        step: the next step; the record is logged as the step before, so a resume keeps it only if that was saved.
    """

    knn_every = config["eval"]["knn_every"]
    if knn_every is None or (epoch + 1) % knn_every:
        return
    train_data, test_data = (load_split(config, split, phase).dataset for split in SPLITS)
    accuracy = online.knn_check(model, train_data, test_data, batch_size, device)
    record = {"step": step - 1, "epoch": epoch, "knn_acc": accuracy}
    _log(path, phase, f"epoch {epoch} knn_acc {accuracy:.4f}", record)


def collapse_count(available: int, wanted: int) -> int:
    """Returns how many inputs to measure collapse on: wanted, or all the available ones, with a warning, if fewer."""

    if available < wanted:
        logger.warning(
            f"Collapse is measured on {available} inputs, all the data has, instead of the {wanted} wanted, "
            "so rankme reads lower."
        )
    return min(available, wanted)


def held_out_inputs(
    config: dict[str, Any],
    load_split: Callable[[dict[str, Any], str, str | None], Labelled],
    count: int,
    phase: str | None = None,
) -> torch.Tensor:
    """Returns count test inputs for `diagnostics.collapse_metrics`, the same for every run on the data.

    Data with fewer gives each of them once, and data with no test split gives training inputs, without
    augmentation. Both log a warning.
    """

    try:
        dataset = load_split(config, "test", phase).dataset
        if len(cast(Sized, dataset)) == 0:
            raise ValueError("The test split is empty.")
    except ValueError as error:
        logger.warning(f"{error} Collapse is measured on training inputs instead.")
        dataset = load_split(config, "train", phase).dataset
    return visualize.held_out(dataset, collapse_count(len(cast(Sized, dataset)), count))


def held_out_masks(loader: DataLoader, inputs: torch.Tensor) -> list[torch.Tensor]:
    """Returns the context_idx and the first of the target_idxs of each mask the loader draws, one after the other.

    Each is repeated for every one of inputs, so their predictions differ only by what the predictor reads in the
    context.
    """

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        masks = loader.collate_fn([(inputs[0], 0)]).masks
    return [idx.expand(len(inputs), -1) for mask in masks for idx in (mask.context_idx, mask.target_idxs[0])]


def train_masked(
    config: dict[str, Any],
    path: pathlib.Path,
    device: torch.device,
    settings: runtime.Settings,
    model: Any,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader,
    num_classes: int,
    training_step: Callable[[Any, Any, int], dict[str, torch.Tensor]],
    load_split: Callable[[dict[str, Any], str, str | None], Labelled],
    schedule: Callable[[int], tuple[float, float | None, float]],
    log_media: Callable[[int, views.Batch, torch.Tensor, torch.Tensor, torch.Tensor], None] | None = None,
    phase: str | None = None,
    probe: online.OnlineProbe | None = None,
) -> online.OnlineProbe | None:
    """Trains a model that predicts masked tokens of a target encoder, from the run's checkpoint to its last step.

    The loop of I-JEPA, V-JEPA and each phase of V-JEPA 2. A step sets the schedule, optimises, moves the target
    encoder, trains the online probe and logs. An epoch ends with the kNN check and a checkpoint.

    Args:
        model: a `jepa.JEPA`.
        loader: yields a `views.Batch`.
        schedule: schedule(step) sets the optimiser's learning rate and weight decay and returns
            (learning rate, weight decay to log or None, target encoder momentum).
        log_media: log_media(step, batch, the target encoder's tokens [B, N, D], the targets as the loss compares
            them [B, N, P], the predictor's last output) logs a step's images every logging.media_every steps. None
            logs none, and the config then needs no such key.
        probe: an online probe to keep training; None starts one if eval.online_probe is on.

    Returns:
        The online probe, or None without one.
    """

    logs_config, eval_config = config["logging"], config["eval"]
    full = logs_config["diagnostics"] == "full"
    batch_size = cast(int, loader.batch_size)
    total = total_steps(config, loader, phase)
    if logs_config["diagnostics_every"]:
        width = max(config["model"]["embedding_dimension"], components.projected_dimension(config["model"]))
        inputs = held_out_inputs(config, load_split, 2 * width, phase)
        held_out = (inputs, *held_out_masks(loader, inputs))
    with contextlib.ExitStack() as hooks:
        target_output, watching = online.watch_target_tokens(model.evaluation_encoder)
        hooks.enter_context(watching)
        if eval_config["online_probe"] and probe is None:
            probe = online.OnlineProbe(
                config["model"]["embedding_dimension"], num_classes, eval_config["probe_lr"], device
            )
        media_every = None if log_media is None else logs_config["media_every"]
        predicted: dict[str, torch.Tensor] = {}
        if media_every:
            hooks.enter_context(
                model.predictor.register_forward_hook(lambda module, args, output: predicted.update(last=output))
            )

        parts: dict[str, Stateful] = {"model": model, "optimizer": optimizer}
        if probe is not None:
            parts["probe"] = probe
        end_epoch = functools.partial(knn, config, model, load_split, batch_size, device, path, phase=phase)
        runtime.compile_modules(settings, *model.children())
        for epoch, step, batch in steps(config, path, loader, parts, device, phase, end_epoch):
            learning_rate, weight_decay, momentum = schedule(step)
            signals: dict[str, float] | None = {} if diagnostics_due(logs_config, step, total) else None
            loss, terms = optimize(
                model, optimizer, training_step, batch, step, device, settings, signals=signals, full=full
            )
            tokens = target_output["tokens"]
            model.update_target_encoder(momentum)

            if probe is not None:
                terms["probe_loss"], terms["probe_acc"] = probe.step(tokens.mean(dim=1), batch.labels)

            if step % logs_config["log_every"] == 0:
                log_step(path, epoch, step, loss, learning_rate, terms, weight_decay, phase)

            if log_media is not None and media_every and step % media_every == 0:
                log_media(step, batch, tokens, model.comparison.compared, predicted["last"])

            # after the images, because its forward passes overwrite the prediction they are drawn from.
            if signals is not None:
                pooled: dict[str, torch.Tensor] | None = {} if full else None
                metrics = diagnostics.collapse_metrics(model, held_out, batch_size, device, pooled)
                if model.target.copies:
                    metrics["target_encoder_distance"] = diagnostics.relative_distance(
                        model.context_encoder, model.target_encoder
                    )
                log_diagnostics(path, epoch, step, {**metrics, **signals}, phase, pooled)

    return probe
