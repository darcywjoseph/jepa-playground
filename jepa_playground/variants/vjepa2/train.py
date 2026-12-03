"""Training script for V-JEPA 2 model.

Usage:
    python -m jepa_playground.variants.vjepa2.train <config.yaml> phases.pretrain.max_steps=100

as per the paper section 2 we implement a two stage training.
1. main phase training on shorter clips with a warmup-constant learning rate schedule
2. finetuning phase training on longer clips with a cooldown learning rate schedule

Differences per the paper:
- cooldown changes clip length only not resolution
- EMA = 0.998 as we use shorter clips so target must follow faster
"""

import argparse
import pathlib
from collections.abc import Sized
from typing import Any, cast

import torch
from torchvision.transforms import v2

from jepa_playground import run
from jepa_playground.config import load_config
from jepa_playground.masking import tube
from jepa_playground.utils import training_utils, video_utils
from jepa_playground.variants.vjepa2.model import VJEPA2


def build(
    config: dict[str, Any], phase: str, device: torch.device
) -> tuple[VJEPA2, torch.optim.Optimizer, torch.utils.data.DataLoader]:
    """Builds a fresh model, its optimiser and the Kinetics-400 loader for one phase.

    Args:
        config: config dict via yaml file
        phase: key into config["phases"]; sets the clip length and the batch size.
        device: where the model lives.

    Returns:
        (model, optimizer, loader). The optimiser's param groups have no learning rate or weight decay
        set yet; the training loop sets both every step. The loader yields
        (videos [B, 3, T, H, W], labels [B], context_idxs list of [B, N_context], target_idxs list of [B, N_target]).
    """

    data_config, mask_config = config["data"], config["mask"]

    phase_config = config["phases"][phase]
    # phase must override certain config values
    model_config = {**config["model"], "num_frames": phase_config["num_frames"]}

    model = VJEPA2(**model_config).to(device)

    collator = tube.TubeMaskCollator(
        model.context_encoder.grid_size,
        model.context_encoder.num_time_steps,
        num_blocks=tuple(mask_config["num_blocks"]),
        spatial_scales=tuple(mask_config["spatial_scales"]),
        aspect_ratio=tuple(mask_config["aspect_ratio"]),
        min_keep=mask_config["min_keep"],
    )

    augmentations = [
        v2.RandomResizedCrop(
            model_config["image_size"],
            scale=tuple(data_config["crop_scale"]),
            ratio=tuple(data_config["crop_aspect_ratio"]),
        ),
        v2.RandomHorizontalFlip(),
    ]

    dataset = video_utils.load_kinetics(
        data_config["data_dir"],
        num_frames=phase_config["num_frames"],
        frame_stride=data_config["frame_stride"],
        size=model_config["image_size"],
        augmentations=augmentations,
        fake=data_config["fake_data"],
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=phase_config["batch_size"],
        shuffle=True,
        drop_last=True,
        collate_fn=collator,
        num_workers=data_config["num_workers"],
    )

    # each phase uses a new optimiser.
    optimizer = torch.optim.AdamW(training_utils.sort_parameter_groups(model.context_encoder, model.predictor))

    return model, optimizer, loader


def train_phase(config: dict[str, Any], phase: str, init: dict[str, torch.Tensor] | None, path: pathlib.Path) -> VJEPA2:
    """Train V-JEPA 2 model for a given phase + save the checkpoint in the run directory.

    Args:
        config: config dict via yaml file
        phase: key into config["phases"]
        init: state dict to start from, or None for a fresh model.
        path: the run directory from `run.start_run`.

    Returns:
        The trained checkpoint.
    """

    optimiser_config, logs_config = config["optimization"], config["logging"]
    phase_config = config["phases"][phase]

    device = training_utils.pick_device(config["runtime"]["device"])
    model, optimizer, loader = build(config, phase, device)
    if init is not None:
        model.load_state_dict(init)

    total_steps = phase_config["epochs"] * len(loader)
    if phase_config["max_steps"] is not None:
        total_steps = min(total_steps, phase_config["max_steps"])
    warmup_steps = round(total_steps * phase_config["warmup_fraction"])

    checkpoint_name = "ckpt-pretrain.pt" if phase == "pretrain" else "ckpt.pt"

    print(
        f"[{phase}] device {device}, {len(cast(Sized, loader.dataset))} videos, {phase_config['num_frames']} frames, "
        f"{len(loader)} steps per epoch, {total_steps} steps, {warmup_steps} warmup steps"
    )

    state = run.load_checkpoint(path, checkpoint_name)
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    first_epoch, step = (0, 0) if state is None else (state["epoch"] + 1, state["step"])
    if step >= total_steps or first_epoch >= phase_config["epochs"]:
        print(f"[{phase}] already finished, nothing to run")

    for epoch in range(first_epoch, phase_config["epochs"]):
        if step >= total_steps:
            break
        run.seed_epoch(config["run"]["seed"], epoch, phase)
        for videos, _, context_idxs, target_idxs in loader:
            if step >= total_steps:
                break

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

            for group in optimizer.param_groups:
                group["lr"] = learning_rate
                if group["decay"]:
                    group["weight_decay"] = optimiser_config["weight_decay"]

            videos = videos.to(device)
            context_idxs = [context_idx.to(device) for context_idx in context_idxs]
            target_idxs = [target_idx.to(device) for target_idx in target_idxs]
            loss = model(videos, context_idxs, target_idxs)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            model.update_target_encoder(optimiser_config["ema"])

            if step % logs_config["log_every"] == 0:
                # check for encoder collapse
                with torch.no_grad():
                    clip_embeddings = model.target_encoder(videos).mean(dim=1)  # [B, D]
                    emb_std = clip_embeddings.std(dim=0).mean().item()

                loss_value = loss.item()
                print(
                    f"[{phase}] epoch {epoch} step {step} loss {loss_value:.2f} lr {learning_rate:.2e} "
                    f"emb_std {emb_std:.4f}"
                )
                run.log(
                    path,
                    {
                        "phase": phase,
                        "step": step,
                        "epoch": epoch,
                        "loss": loss_value,
                        "lr": learning_rate,
                        "emb_std": emb_std,
                    },
                )

            step += 1

        run.save_checkpoint(
            path,
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "step": step,
                "phase": phase,
                "config": config,
            },
            checkpoint_name,
        )

    return model


def main() -> None:
    """Read config and run two stage training."""

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "config", help="Path to a YAML config, e.g. jepa_playground/variants/vjepa2/configs/kinetics400_VJEPA2.yaml"
    )
    parser.add_argument(
        "overrides", nargs="*", help="config values to replace, as section.key=value, e.g. optimization.lr=3e-4"
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config, args.overrides)
    except ValueError as error:
        parser.error(str(error))

    try:
        path = run.start_run(config, training_utils.pick_device(config["runtime"]["device"]))
    except (FileExistsError, ValueError) as error:
        parser.error(str(error))

    if config["pretrain_checkpoint"] is None:
        init = train_phase(config, "pretrain", None, path).state_dict()
    else:
        init = torch.load(config["pretrain_checkpoint"], map_location="cpu")["model"]

    train_phase(config, "cooldown", init, path)
    print(f"saved {path / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
