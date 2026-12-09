"""Training script for V-JEPA 2 model.

Usage:
    python -m jepa_playground.variants.vjepa2.train <config.yaml> phases.pretrain.max_steps=100

as per the paper section 2 we implement a two stage training.
1. main phase training on shorter clips with a warmup-constant learning rate schedule
2. finetuning phase training on longer clips with a cooldown learning rate schedule

Differences per the paper:
- cooldown changes clip length only not resolution
"""

import argparse
import logging
import pathlib
from collections.abc import Sequence, Sized
from typing import Any, cast

import torch
from torch import nn
from torchvision.transforms import v2

from jepa_playground import components, configure_logging, run, runtime
from jepa_playground.config import load_config
from jepa_playground.data import SPLITS, Labelled, images, video
from jepa_playground.eval import diagnostics, online
from jepa_playground.masking import tube
from jepa_playground.utils import training_utils
from jepa_playground.variants.vjepa.model import VJEPA
from jepa_playground.variants.vjepa.train import build_model, log_media

logger = logging.getLogger(__name__)


def load_clips(config: dict[str, Any], phase: str, split: str, augmentations: Sequence[nn.Module] = ()) -> Labelled:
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


def load_split(config: dict[str, Any], split: str, phase: str) -> Labelled:
    """Returns split of data.dataset as the phase's centre clips without augmentation, for evaluation."""

    return load_clips(config, phase, split)


def build(
    config: dict[str, Any], device: torch.device, phase: str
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

    device = training_utils.pick_device(config["runtime"]["device"])
    model, optimizer, loader, num_classes = build(config, device, phase)
    if init is not None:
        model.load_state_dict(init)

    # the probe and the media read the training forward pass rather than running the model again.
    target_output, watching = online.watch_target_tokens(model.evaluation_encoder)
    if eval_config["online_probe"] and probe is None:
        probe = online.OnlineProbe(config["model"]["embedding_dimension"], num_classes, eval_config["probe_lr"], device)
    media_every = logs_config.get("media_every")
    predicted: dict[str, torch.Tensor] = {}
    if media_every:
        # the predictor runs once per mask type, so this holds the last type's output.
        model.predictor.register_forward_hook(lambda module, args, output: predicted.update(tokens=output))

    total_steps = phase_config["epochs"] * len(loader)
    if phase_config["max_steps"] is not None:
        total_steps = min(total_steps, phase_config["max_steps"])
    warmup_steps = round(total_steps * phase_config["warmup_fraction"])

    checkpoint_name = "ckpt-pretrain.pt" if phase == "pretrain" else "ckpt.pt"

    logger.info(
        f"[{phase}] device {device}, {len(cast(Sized, loader.dataset))} videos, {phase_config['num_frames']} frames, "
        f"{len(loader)} steps per epoch, {total_steps} steps, {warmup_steps} warmup steps"
    )

    state = run.load_checkpoint(path, checkpoint_name)
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if probe is not None:
            probe.load_state_dict(state["probe"])
    runtime.compile_modules(settings, *model.children())
    first_epoch, step = (0, 0) if state is None else (state["epoch"] + 1, state["step"])
    if step >= total_steps or first_epoch >= phase_config["epochs"]:
        logger.info(f"[{phase}] already finished, nothing to run")

    for epoch in range(first_epoch, phase_config["epochs"]):
        if step >= total_steps:
            break
        run.seed_epoch(config["run"]["seed"], epoch, phase)
        for videos, labels, context_idxs, target_idxs in loader:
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

            training_utils.set_lr_and_weight_decay(optimizer, learning_rate, optimiser_config["weight_decay"])

            videos = videos.to(device)
            context_idxs = [context_idx.to(device) for context_idx in context_idxs]
            target_idxs = [target_idx.to(device) for target_idx in target_idxs]
            with runtime.autocast(device, settings):
                terms = training_step(model, (videos, labels, context_idxs, target_idxs), step)
            loss = terms.pop("loss")

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            model.update_target_encoder(optimiser_config["ema"])

            if probe is not None:
                probe_loss, probe_acc = probe.step(target_output["tokens"].mean(dim=1), labels.to(device))

            if step % logs_config["log_every"] == 0:
                # check for encoder collapse
                emb = diagnostics.embedding_diagnostics(model.evaluation_encoder, videos)
                probed = {name: value.item() for name, value in terms.items()}
                if probe is not None:
                    probed |= {"probe_loss": probe_loss.item(), "probe_acc": probe_acc.item()}

                loss_value = loss.item()
                logger.info(
                    f"[{phase}] epoch {epoch} step {step} loss {loss_value:.2f} lr {learning_rate:.2e} "
                    f"emb_std {emb['emb_std']:.4f} emb_std_min {emb['emb_std_min']:.4f} emb_rank {emb['emb_rank']:.1f}"
                    + "".join(f" {name} {value:.3f}" for name, value in probed.items())
                )
                run.log(
                    path,
                    {
                        "phase": phase,
                        "step": step,
                        "epoch": epoch,
                        "loss": loss_value,
                        "lr": learning_rate,
                        **emb,
                        **probed,
                    },
                )

            if media_every and step % media_every == 0:
                log_media(
                    path,
                    step,
                    videos,
                    context_idxs[-1],
                    target_idxs[-1],
                    target_output["tokens"],
                    predicted["tokens"],
                    config["model"]["tubelet_size"],
                    f"{phase}/",
                )

            step += 1

        knn_every = eval_config["knn_every"]
        if knn_every is not None and (epoch + 1) % knn_every == 0:
            train_data, test_data = (load_clips(config, phase, split).dataset for split in SPLITS)
            knn_acc = online.knn_check(model, train_data, test_data, phase_config["batch_size"], device)
            logger.info(f"[{phase}] epoch {epoch} knn_acc {knn_acc:.4f}")
            # logged as the last step trained and before the checkpoint, so a resume keeps it only if that was saved.
            run.log(path, {"phase": phase, "step": step - 1, "epoch": epoch, "knn_acc": knn_acc})

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
            "phase": phase,
            "config": config,
        }
        if probe is not None:
            checkpoint["probe"] = probe.state_dict()
        run.save_checkpoint(path, checkpoint, checkpoint_name)

    watching.remove()
    return model, probe


def main() -> None:
    """Read config and run two stage training."""

    configure_logging()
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
        video.check_dataset(config["data"]["dataset"])
        images.build_augmentations(config["data"]["augmentations"], config["model"]["image_size"], v2)
        components.check(config)
        checkpoint = config["pretrain_checkpoint"]
        if checkpoint is not None and not pathlib.Path(checkpoint).is_file():
            raise ValueError(
                f"pretrain_checkpoint is {checkpoint!r}, which is not a file. Set it to a run's ckpt-pretrain.pt, "
                "or to null to run pretrain."
            )
        if config["eval"]["knn_every"] is not None and not config["data"]["test_fraction"]:
            raise ValueError("eval.knn_every tests on held-out videos, but data.test_fraction is 0.")
        if config["phases"]["cooldown"]["warmup_fraction"]:
            raise ValueError(
                f"phases.cooldown.warmup_fraction is {config['phases']['cooldown']['warmup_fraction']}, but the "
                "cooldown has no warmup: its learning rate falls in a line from lr to final_lr. Set it to 0."
            )
        frames = {config["phases"][phase]["num_frames"] for phase in ("pretrain", "cooldown")}
        parts = (config["model"]["encoder"], config["model"]["predictor"])
        if len(frames) > 1 and parts != ("vit_rope", "transformer_rope"):
            raise ValueError(
                f"model.encoder and model.predictor are {' and '.join(parts)}, but only the RoPE parts carry their "
                "weights from one clip length to another: a sin-cos position table is sized for one. Use vit_rope "
                "and transformer_rope, or give both phases the same num_frames."
            )
    except ValueError as error:
        parser.error(str(error))

    try:
        device = training_utils.pick_device(config["runtime"]["device"])
        settings = runtime.setup(device, config["runtime"])
        path = run.start_run(config, device, settings)
    except (FileExistsError, ValueError) as error:
        parser.error(str(error))

    probe = None
    if config["pretrain_checkpoint"] is None:
        model, probe = train_phase(config, "pretrain", None, path, settings)
        init = model.state_dict()
    else:
        init = torch.load(config["pretrain_checkpoint"], map_location="cpu")["model"]

    train_phase(config, "cooldown", init, path, settings, probe)
    print(f"saved {path / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
