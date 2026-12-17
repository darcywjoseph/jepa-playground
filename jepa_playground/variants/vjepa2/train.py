"""Training script for V-JEPA 2 model.

Usage:
    python -m jepa_playground.variants.vjepa2.train <config.yaml> phases.pretrain.max_steps=100

as per the paper section 2 we implement a two stage training.
1. main phase training on shorter clips with a warmup-constant learning rate schedule
2. finetuning phase training on longer clips with a cooldown learning rate schedule

Differences per the paper:
- cooldown changes clip length only not resolution
"""

import contextlib
import functools
import logging
import pathlib
from collections.abc import Sequence, Sized
from typing import Any, cast

import torch
from torch import nn
from torchvision.transforms import v2

from jepa_playground import fit, runtime, variants
from jepa_playground.data import Labelled, images, video
from jepa_playground.eval import diagnostics, online
from jepa_playground.masking import tube
from jepa_playground.utils import general_utils, training_utils
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa.model import VJEPA
from jepa_playground.variants.vjepa.train import build_model, log_media

logger = logging.getLogger(__name__)


def load_clips(
    config: dict[str, Any], phase: str | None, split: str, augmentations: Sequence[nn.Module] = ()
) -> Labelled:
    """Returns split of data.dataset as clips of the phase's num_frames frames; centre clips without augmentations."""

    data_config = config["data"]
    return video.load_videos(
        data_config["dataset"],
        data_config["data_dir"],
        split,
        config["phases"][phase]["num_frames"],
        data_config["frame_stride"],
        config["model"]["image_size"],
        data_config["test_fraction"],
        augmentations,
        fake=data_config["fake_data"],
    )


def load_split(config: dict[str, Any], split: str, phase: str | None) -> Labelled:
    """Returns split of data.dataset as the phase's centre clips without augmentation, for evaluation."""

    return load_clips(config, phase, split)


def build(
    config: dict[str, Any], device: torch.device, phase: str | None
) -> tuple[VJEPA, torch.optim.Optimizer, torch.utils.data.DataLoader, int]:
    """Builds a fresh model, its optimiser and the training loader of data.dataset for one phase.

    Args:
        config: config dict via yaml file
        device: where the model lives.
        phase: key into config["phases"]; sets the clip length and the batch size.

    Returns:
        (model, optimizer, loader, num_classes). The optimiser's param groups have no learning rate or weight decay
        set yet; the training loop sets both every step. The loader yields
        (videos [B, 3, T, H, W], labels [B], context_idxs list of [B, N_context], target_idxs list of [B, N_target]).
    """

    data_config, mask_config = config["data"], config["mask"]

    phase_config = config["phases"][phase]
    # phase must override certain config values
    model_config = {**config["model"], "num_frames": phase_config["num_frames"]}

    model = build_model({**config, "model": model_config}).to(device)

    collator = tube.TubeMaskCollator(
        cast(int, model.context_encoder.grid_size),
        cast(int, model.context_encoder.num_time_steps),
        num_blocks=tuple(mask_config["num_blocks"]),
        spatial_scales=tuple(mask_config["spatial_scales"]),
        aspect_ratio=tuple(mask_config["aspect_ratio"]),
        min_keep=mask_config["min_keep"],
    )

    augmentations = images.build_augmentations(data_config["augmentations"], model_config["image_size"], v2)

    train_set = load_clips(config, phase, "train", augmentations)

    loader = torch.utils.data.DataLoader(
        train_set.dataset,
        batch_size=phase_config["batch_size"],
        shuffle=True,
        drop_last=True,
        collate_fn=collator,
        num_workers=data_config["num_workers"],
    )

    # each phase uses a new optimiser.
    optimizer = torch.optim.AdamW(
        training_utils.sort_parameter_groups(model.context_encoder, model.predictor), **runtime.adamw_options(device)
    )

    return model, optimizer, loader, train_set.num_classes


def training_step(model: VJEPA, batch: Sequence[Any], step: int) -> dict[str, torch.Tensor]:
    """Returns {"loss": the loss to backpropagate, and its parts if regularised} for a batch on the model's device.

    Args:
        batch: (videos [B, 3, T, H, W], labels [B], context_idxs list of [B, N_context], target_idxs list of
            [B, N_target]).
        step: the optimiser step, which seeds the regulariser.
    """

    videos, _, context_idxs, target_idxs = batch
    terms: dict[str, torch.Tensor] = model(videos, context_idxs, target_idxs, step)
    return terms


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

    optimiser_config, logs_config, eval_config = config["optimization"], config["logging"], config["eval"]
    phase_config = config["phases"][phase]

    device = general_utils.pick_device(config["runtime"]["device"])
    model, optimizer, loader, num_classes = build(config, device, phase)
    if init is not None:
        model.load_state_dict(init)

    with contextlib.ExitStack() as hooks:
        target_output, watching = online.watch_target_tokens(model.evaluation_encoder)
        hooks.enter_context(watching)
        if eval_config["online_probe"] and probe is None:
            probe = online.OnlineProbe(
                config["model"]["embedding_dimension"], num_classes, eval_config["probe_lr"], device
            )
        media_every = logs_config.get("media_every")
        predicted: dict[str, torch.Tensor] = {}
        if media_every:
            hooks.enter_context(
                model.predictor.register_forward_hook(
                    lambda module, args, output: predicted.update(last_mask_type=output)
                )
            )

        total_steps = fit.total_steps(config, loader, phase)
        warmup_steps = training_utils.warmup_steps(total_steps, phase_config["warmup_fraction"])

        logger.info(
            f"[{phase}] device {device}, {len(cast(Sized, loader.dataset))} videos, "
            f"{phase_config['num_frames']} frames, {len(loader)} steps per epoch, {total_steps} steps, "
            f"{warmup_steps} warmup steps"
        )

        parts: dict[str, fit.Stateful] = {"model": model, "optimizer": optimizer}
        if probe is not None:
            parts["probe"] = probe
        knn = functools.partial(
            fit.knn, config, model, load_split, phase_config["batch_size"], device, path, phase=phase
        )
        runtime.compile_modules(settings, *model.children())
        for epoch, step, batch in fit.steps(config, path, loader, parts, device, phase, knn):
            if phase == "pretrain":
                learning_rate = training_utils.warmup_cosine_schedule(
                    step,
                    total_steps,
                    warmup_steps,
                    optimiser_config["start_lr"],
                    optimiser_config["lr"],
                    optimiser_config["lr"],
                )
            else:
                learning_rate = training_utils.linear_schedule(
                    step,
                    total_steps,
                    optimiser_config["lr"],
                    optimiser_config["final_lr"],
                )

            training_utils.set_lr_and_weight_decay(optimizer, learning_rate, optimiser_config["weight_decay"])

            videos, labels, context_idxs, target_idxs = batch
            loss, terms = fit.optimize(model, optimizer, training_step, batch, step, device, settings)
            tokens = target_output["tokens"]

            model.update_target_encoder(optimiser_config["ema"])

            if probe is not None:
                terms["probe_loss"], terms["probe_acc"] = probe.step(tokens.mean(dim=1), labels)

            if step % logs_config["log_every"] == 0:
                emb = diagnostics.embedding_diagnostics(model.evaluation_encoder, videos)
                fit.log_step(path, epoch, step, loss, learning_rate, emb, terms, phase=phase)

            if media_every and step % media_every == 0:
                log_media(
                    path,
                    step,
                    videos,
                    context_idxs[-1],
                    target_idxs[-1],
                    tokens,
                    predicted["last_mask_type"],
                    config["model"]["tubelet_size"],
                    f"{phase}/",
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


variants.register("vjepa2", variants.Method(build, training_step, load_split))


def main() -> None:
    """Reads the config and its overrides from the command line, checks them and trains."""

    fit.main(__doc__, train, check)


if __name__ == "__main__":
    main()
