"""Train V-JEPA

Usage:
    python -m jepa_playground.variants.vjepa.train <config.yaml> optimization.lr=3e-4 data.fake_data=true
"""

import argparse
from collections.abc import Sized
from typing import Any, cast

import torch
from torchvision.transforms import v2

from jepa_playground import ema, run
from jepa_playground.config import load_config
from jepa_playground.masking import tube
from jepa_playground.utils import training_utils, video_utils
from jepa_playground.variants.vjepa.model import VJEPA


def build(
    config: dict[str, Any], device: torch.device
) -> tuple[VJEPA, torch.optim.Optimizer, torch.utils.data.DataLoader]:
    """Builds the model, its optimiser and the Kinetics-400 loader with the tube-mask collator.

    Args:
        config: config dict loaded from a yaml file.
        device: where the model lives.

    Returns:
        (model, optimizer, loader). The optimiser's param groups have no learning rate or weight decay
        set yet; the training loop sets both every step. The loader yields
        (videos [B, 3, T, H, W], labels [B], context_idxs list of [B, N_context], target_idxs list of [B, N_target]).
    """

    data_config, mask_config, model_config = config["data"], config["mask"], config["model"]

    model = VJEPA(**model_config).to(device)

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
        num_frames=model_config["num_frames"],
        frame_stride=data_config["frame_stride"],
        size=model_config["image_size"],
        augmentations=augmentations,
        fake=data_config["fake_data"],
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=data_config["batch_size"],
        shuffle=True,
        drop_last=True,
        collate_fn=collator,
        num_workers=data_config["num_workers"],
    )

    # context encoder and predictor are trained by gradients; the target encoder by EMA.
    optimizer = torch.optim.AdamW(training_utils.sort_parameter_groups(model.context_encoder, model.predictor))

    return model, optimizer, loader


def train(config: dict[str, Any]) -> VJEPA:
    """Train V-JEPA in a new run directory and save a checkpoint after each epoch.

    Args:
        config: config dict loaded from a yaml file.

    Returns:
        The trained model.
    """

    optimiser_config, logs_config = config["optimization"], config["logging"]

    device = training_utils.pick_device(config["runtime"]["device"])
    path = run.start_run(config, device)
    model, optimizer, loader = build(config, device)

    total_steps = optimiser_config["epochs"] * len(loader)
    if optimiser_config["max_steps"] is not None:
        total_steps = min(total_steps, optimiser_config["max_steps"])

    warmup_steps = max(1, round(total_steps * optimiser_config["warmup_fraction"]))
    # schedules run as if training were schedule_scale times longer then stop.
    schedule_steps = round(total_steps * optimiser_config["schedule_scale"])

    print(
        f"device {device}, {len(cast(Sized, loader.dataset))} videos, {len(loader)} steps per epoch, "
        f"{total_steps} steps, {warmup_steps} warmup steps"
    )

    state = run.load_checkpoint(path)
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    first_epoch, step = (0, 0) if state is None else (state["epoch"] + 1, state["step"])
    if step >= total_steps or first_epoch >= optimiser_config["epochs"]:
        print("already finished, nothing to run")

    for epoch in range(first_epoch, optimiser_config["epochs"]):
        if step >= total_steps:
            break
        run.seed_epoch(config["run"]["seed"], epoch)
        for videos, _, context_idxs, target_idxs in loader:
            if step >= total_steps:
                break

            learning_rate = training_utils.warmup_cosine_schedule(
                step,
                schedule_steps,
                warmup_steps,
                optimiser_config["start_lr"],
                optimiser_config["lr"],
                optimiser_config["final_lr"],
            )
            weight_decay = training_utils.linear_schedule(
                step,
                schedule_steps,
                optimiser_config["weight_decay"],
                optimiser_config["final_weight_decay"],
            )

            for group in optimizer.param_groups:
                group["lr"] = learning_rate
                if group["decay"]:
                    group["weight_decay"] = weight_decay

            # forward pass
            videos = videos.to(device)
            context_idxs = [context_idx.to(device) for context_idx in context_idxs]
            target_idxs = [target_idx.to(device) for target_idx in target_idxs]
            loss = model(videos, context_idxs, target_idxs)

            # backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # ema update of target encoder
            model.update_target_encoder(ema.momentum_at(step, schedule_steps, *optimiser_config["ema"]))

            if step % logs_config["log_every"] == 0:
                # check for collapse.
                with torch.no_grad():
                    clip_embeddings = model.target_encoder(videos).mean(dim=1)  # [B, D]
                    emb_std = clip_embeddings.std(dim=0).mean().item()

                loss_value = loss.item()
                print(
                    f"epoch {epoch} step {step} loss {loss_value:.2f} lr {learning_rate:.2e} "
                    f"wd {weight_decay:.3f} emb_std {emb_std:.4f}"
                )
                run.log(
                    path,
                    {
                        "step": step,
                        "epoch": epoch,
                        "loss": loss_value,
                        "lr": learning_rate,
                        "wd": weight_decay,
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
                "config": config,
            },
        )

    return model


def main() -> None:
    """Reads the config and launches training."""

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "config", help="Path to a YAML config, e.g. jepa_playground/variants/vjepa/configs/kinetics400_VJEPA.yaml"
    )
    parser.add_argument(
        "overrides", nargs="*", help="config values to replace, as section.key=value, e.g. optimization.lr=3e-4"
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config, args.overrides)
        run.check_resume(config)
    except ValueError as error:
        parser.error(str(error))

    try:
        train(config)
    except FileExistsError as error:
        parser.error(str(error))
    print(f"saved {run.run_dir(config) / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
