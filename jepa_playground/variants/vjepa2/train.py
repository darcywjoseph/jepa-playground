"""Training script for V-JEPA 2 model.

Usage:
    python -m jepa_playground.variants.vjepa2.train <config.yaml> phases.pretrain.max_steps=100

as per the paper section 2 we implement a two stage training.
1. main phase training on shorter clips with a warmup-constant learning rate schedule
2. finetuning phase training on longer clips with a cooldown learning rate schedule

Differences per the paper:
- cooldown changes clip length only not resolution
"""

import functools
import logging
import pathlib
from collections.abc import Sized
from typing import Any, cast

import torch

from jepa_playground import fit, runtime, variants
from jepa_playground.data import Labelled
from jepa_playground.eval import online
from jepa_playground.utils import general_utils, training_utils
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa.model import VJEPA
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
) -> tuple[VJEPA, torch.optim.Optimizer, torch.utils.data.DataLoader, int]:
    """Builds a fresh model, its optimiser and the training loader for one phase, as V-JEPA's `build` does."""

    return vjepa_train.build(as_vjepa(config, phase), device)


def train_phase(
    config: dict[str, Any],
    phase: str,
    init: dict[str, torch.Tensor] | None,
    path: pathlib.Path,
    settings: runtime.Settings,
    probe: online.OnlineProbe | None = None,
) -> tuple[VJEPA, online.OnlineProbe | None]:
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

    device = general_utils.pick_device(config["runtime"]["device"])
    model, optimizer, loader, num_classes = build(config, device, phase)
    if init is not None:
        model.load_state_dict(init)

    total_steps = fit.total_steps(config, loader, phase)
    warmup_steps = training_utils.warmup_steps(total_steps, phase_config["warmup_fraction"])
    logger.info(
        f"[{phase}] device {device}, {len(cast(Sized, loader.dataset))} videos, "
        f"{phase_config['num_frames']} frames, {len(loader)} steps per epoch, {total_steps} steps, "
        f"{warmup_steps} warmup steps"
    )

    def schedule(step: int) -> tuple[float, None, float]:
        peak = optimiser_config["lr"]
        if phase == "pretrain":
            start = optimiser_config["start_lr"]
            learning_rate = training_utils.warmup_cosine_schedule(step, total_steps, warmup_steps, start, peak, peak)
        else:
            learning_rate = training_utils.linear_schedule(step, total_steps, peak, optimiser_config["final_lr"])
        training_utils.set_lr_and_weight_decay(optimizer, learning_rate, optimiser_config["weight_decay"])
        return learning_rate, None, optimiser_config["ema"]

    probe = fit.train_masked(
        config,
        path,
        device,
        settings,
        model,
        optimizer,
        loader,
        num_classes,
        vjepa_train.training_step,
        load_split,
        schedule,
        functools.partial(log_media, path, config["model"]["tubelet_size"], prefix=f"{phase}/"),
        phase,
        probe,
    )
    return model, probe


def check(config: dict[str, Any]) -> None:
    """Raises ValueError, in one line, unless V-JEPA's checks pass and the phases and pretrain_checkpoint can work."""

    vjepa_train.check(config)
    checkpoint = config["pretrain_checkpoint"]
    if checkpoint is not None and not pathlib.Path(checkpoint).is_file():
        raise ValueError(
            f"pretrain_checkpoint is {checkpoint!r}, which is not a file. Set it to a run's ckpt-pretrain.pt, "
            "or to null to run pretrain."
        )
    if config["phases"]["cooldown"]["warmup_fraction"]:
        raise ValueError(
            f"phases.cooldown.warmup_fraction is {config['phases']['cooldown']['warmup_fraction']}, but the "
            "cooldown has no warmup: its learning rate falls in a line from lr to final_lr. Set it to 0."
        )
    frames = {phase_config["num_frames"] for phase_config in config["phases"].values()}
    parts = (config["model"]["encoder"], config["model"]["predictor"])
    if len(frames) > 1 and parts != ("vit_rope", "transformer_rope"):
        raise ValueError(
            f"model.encoder and model.predictor are {' and '.join(parts)}, but only the RoPE parts carry their "
            "weights from one clip length to another: a sin-cos position table is sized for one. Use vit_rope "
            "and transformer_rope, or give both phases the same num_frames."
        )


def train(config: dict[str, Any]) -> None:
    """Trains each phase in turn in a new run directory, the pretrain phase only without pretrain_checkpoint."""

    _, settings, path = fit.start(config)
    probe = None
    if config["pretrain_checkpoint"] is None:
        model, probe = train_phase(config, "pretrain", None, path, settings)
        init = model.state_dict()
    else:
        init = torch.load(config["pretrain_checkpoint"], map_location="cpu")["model"]

    train_phase(config, "cooldown", init, path, settings, probe)


variants.register("vjepa2", variants.Method(build, vjepa_train.training_step, load_split, check=check))


def main() -> None:
    """Reads the config and its overrides from the command line, checks them and trains."""

    fit.main(__doc__, train)


if __name__ == "__main__":
    main()
