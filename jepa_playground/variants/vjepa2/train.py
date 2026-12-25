"""Training script for V-JEPA 2 model.

Usage:
    jepa-playground train vjepa2/kinetics400_VJEPA2 phases.pretrain.max_steps=100

as per the paper section 2 we implement a two stage training.
1. main phase training on shorter clips with a warmup-constant learning rate schedule
2. finetuning phase training on longer clips with a cooldown learning rate schedule

Differences from the official code:
- the cooldown starts with a new optimiser state; the official one carries it over from pretraining
- clips take every data.frameskip-th frame; the official code samples 4 frames per second
- the cooldown's learning rate falls to its final value; the official schedule is stretched by 1.25 and ends above it
"""

import functools
import logging
import pathlib
from collections.abc import Sized
from typing import Any, cast

import torch

from jepa_playground import components, runtime, training, variants
from jepa_playground.data import Labelled
from jepa_playground.eval import online
from jepa_playground.jepa import JEPA, training_step
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa.train import log_media

logger = logging.getLogger(__name__)


def as_vjepa(config: dict[str, Any], phase: str | None) -> dict[str, Any]:
    """Returns config as V-JEPA reads it for one phase: the phase's clip length and batch size."""

    phase_config = config["phases"][phase]
    return {
        **config,
        "model": {**config["model"], "num_frames": phase_config["num_frames"]},
        "data": {**config["data"], "batch_size": phase_config["batch_size"]},
    }


def load_split(config: dict[str, Any], split: str, phase: str | None) -> Labelled:
    """Returns split of data.dataset as the phase's centre clips without augmentation, for evaluation."""

    return vjepa_train.load_split(as_vjepa(config, phase), split)


def build(
    config: dict[str, Any], device: torch.device, phase: str | None
) -> tuple[JEPA, torch.optim.Optimizer, torch.utils.data.DataLoader, int]:
    """Builds a fresh model, its optimiser and the training loader for one phase, as V-JEPA's `build` does."""

    return vjepa_train.build(as_vjepa(config, phase), device)


def train_phase(
    config: dict[str, Any],
    phase: str,
    init: dict[str, torch.Tensor] | None,
    path: pathlib.Path,
    settings: runtime.Settings,
    probe: online.OnlineProbe | None = None,
) -> tuple[JEPA, online.OnlineProbe | None]:
    """Train V-JEPA 2 model for a given phase + save the checkpoint in the run directory.

    Args:
        config: config dict via yaml file
        phase: key into config["phases"]
        init: state dict to start from, or None for a fresh model.
        path: the run directory from `run.start_run`.
        settings: the speed settings from `runtime.setup`.
        probe: the previous phase's online probe to keep training; None starts one if eval.online_probe is on.

    Returns:
        The trained model and its online probe, or None without one.
    """

    optimiser_config, phase_config = config["optimization"], config["phases"][phase]

    device = runtime.pick_device(config["runtime"]["device"])
    model, optimizer, loader, num_classes = build(config, device, phase)
    if init is not None:
        model.load_state_dict(init)

    total_steps = training.total_steps(config, loader, phase)
    warmup_steps = training.warmup_steps(total_steps, phase_config.get("warmup_fraction", 0.0))
    logger.info(
        f"[{phase}] device {device}, {len(cast(Sized, loader.dataset))} videos, "
        f"{phase_config['num_frames']} frames, {len(loader)} steps per epoch, {total_steps} steps, "
        f"{warmup_steps} warmup steps"
    )

    def schedule(step: int) -> tuple[float, None, float]:
        peak = optimiser_config["lr"]
        if phase == "pretrain":
            start = optimiser_config["start_lr"]
            learning_rate = training.warmup_cosine_schedule(step, total_steps, warmup_steps, start, peak, peak)
        else:
            learning_rate = training.linear_schedule(step, total_steps, peak, optimiser_config["final_lr"])
        training.set_lr_and_weight_decay(optimizer, learning_rate, optimiser_config["weight_decay"])
        return learning_rate, None, optimiser_config["ema"]

    probe = training.train_masked(
        config,
        path,
        device,
        settings,
        model,
        optimizer,
        loader,
        num_classes,
        training_step,
        load_split,
        schedule,
        functools.partial(log_media, path, config["model"]["tubelet_size"], prefix=f"{phase}/"),
        phase,
        probe,
    )
    return model, probe


def check(config: dict[str, Any]) -> None:
    """Raises ValueError, in one line, unless V-JEPA's checks pass and the phases and pretrain_checkpoint can work."""

    checkpoint = config["pretrain_checkpoint"]
    if checkpoint is not None and not pathlib.Path(checkpoint).is_file():
        raise ValueError(
            f"pretrain_checkpoint is {checkpoint!r}, which is not a file. Set it to a run's ckpt-pretrain.pt, "
            "or to null to run pretrain."
        )
    for phase, phase_config in config["phases"].items():
        if phase == "pretrain" and checkpoint is not None:
            continue
        components.check_num_frames(
            f"phases.{phase}.num_frames", phase_config["num_frames"], config["model"]["tubelet_size"]
        )
        vjepa_train.check(as_vjepa(config, phase))
    frames = {phase_config["num_frames"] for phase_config in config["phases"].values()}
    parts = (config["model"]["encoder"], config["model"]["predictor"])
    if len(frames) > 1 and parts != ("vit_rope", "transformer_rope"):
        raise components.NeedsSetting(
            f"model.encoder and model.predictor are {' and '.join(parts)}, but only the RoPE parts carry their "
            "weights from one clip length to another: a sin-cos position table is sized for one. Use vit_rope "
            "and transformer_rope, or give both phases the same num_frames.",
            "phases.cooldown.num_frames",
            [config["phases"]["pretrain"]["num_frames"]],
        )


def train(config: dict[str, Any]) -> None:
    """Trains each phase in turn in a new run directory, the pretrain phase only without pretrain_checkpoint."""

    _, settings, path = training.start(config)
    probe = None
    if config["pretrain_checkpoint"] is None:
        model, probe = train_phase(config, "pretrain", None, path, settings)
        init = model.state_dict()
    else:
        init = torch.load(config["pretrain_checkpoint"], map_location="cpu")["model"]

    train_phase(config, "cooldown", init, path, settings, probe)


variants.register("vjepa2", variants.Method(build, training_step, load_split, check=check, train=train))

if __name__ == "__main__":
    training.main(__doc__)
