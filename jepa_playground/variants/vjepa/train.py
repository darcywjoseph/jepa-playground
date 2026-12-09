"""Train V-JEPA

Usage:
    python -m jepa_playground.variants.vjepa.train <config.yaml> optimization.lr=3e-4 data.fake_data=true
"""

import argparse
import logging
import pathlib
from collections.abc import Sequence, Sized
from typing import Any, cast

import torch
from torch import nn
from torchvision.transforms import v2

from jepa_playground import components, configure_logging, ema, run, runtime, targets
from jepa_playground.config import load_config
from jepa_playground.data import SPLITS, Labelled, images, to_pixels, video
from jepa_playground.eval import diagnostics, online, visualize
from jepa_playground.masking import tube
from jepa_playground.utils import training_utils
from jepa_playground.variants.vjepa.model import VJEPA

logger = logging.getLogger(__name__)


def load_clips(config: dict[str, Any], split: str, augmentations: Sequence[nn.Module] = ()) -> Labelled:
    """Returns split of data.dataset as clips of model.num_frames frames; centre clips without augmentations."""

    data_config, model_config = config["data"], config["model"]
    return video.load_videos(
        data_config["dataset"],
        data_config["data_dir"],
        split,
        model_config["num_frames"],
        data_config["frame_stride"],
        model_config["image_size"],
        data_config["test_fraction"],
        augmentations,
        fake=data_config["fake_data"],
    )


def load_split(config: dict[str, Any], split: str, phase: str | None = None) -> Labelled:
    """Returns split of data.dataset as centre clips without augmentation, for evaluation; phase is unused."""

    return load_clips(config, split)


def build_model(config: dict[str, Any]) -> VJEPA:
    """Builds V-JEPA from the parts the config names in model.encoder, model.predictor and the loss section."""

    model_config, loss_config = config["model"], config["loss"]
    encoder = components.lookup(components.ENCODERS, model_config["encoder"], "model.encoder")(
        image_size=model_config["image_size"],
        patch_size=model_config["patch_size"],
        embedding_dimension=model_config["embedding_dimension"],
        depth=model_config["depth"],
        num_heads=model_config["num_heads"],
        num_frames=model_config["num_frames"],
        tubelet_size=model_config["tubelet_size"],
    )
    predictor = components.lookup(components.PREDICTORS, model_config["predictor"], "model.predictor")(
        encoder.grid_size,
        embedding_dimension=model_config["embedding_dimension"],
        predictor_dimension=model_config["predictor_dimension"],
        depth=model_config["predictor_depth"],
        num_heads=model_config["num_heads"],
        num_time_steps=encoder.num_time_steps,
        num_mask_tokens=len(config["mask"]["num_blocks"]),
        zero_init_mask_tokens=True,
    )
    prediction_loss = components.lookup(components.PREDICTION_LOSSES, loss_config["prediction"], "loss.prediction")
    target = components.lookup(targets.TARGETS, loss_config["target"], "loss.target")
    regularizer = components.lookup(components.REGULARIZERS, loss_config["regularizer"], "loss.regularizer")
    return VJEPA(encoder, predictor, prediction_loss, target, regularizer, loss_config["regularizer_weight"])


def build(
    config: dict[str, Any], device: torch.device, phase: str | None = None
) -> tuple[VJEPA, torch.optim.Optimizer, torch.utils.data.DataLoader, int]:
    """Builds the model, its optimiser and the training loader of data.dataset with the tube-mask collator.

    Args:
        config: config dict loaded from a yaml file.
        device: where the model lives.
        phase: unused; V-JEPA trains in one phase.

    Returns:
        (model, optimizer, loader, num_classes). The optimiser's param groups have no learning rate or weight decay
        set yet; the training loop sets both every step. The loader yields
        (videos [B, 3, T, H, W], labels [B], context_idxs list of [B, N_context], target_idxs list of [B, N_target]).
    """

    data_config, mask_config, model_config = config["data"], config["mask"], config["model"]

    model = build_model(config).to(device)

    collator = tube.TubeMaskCollator(
        cast(int, model.context_encoder.grid_size),
        cast(int, model.context_encoder.num_time_steps),
        num_blocks=tuple(mask_config["num_blocks"]),
        spatial_scales=tuple(mask_config["spatial_scales"]),
        aspect_ratio=tuple(mask_config["aspect_ratio"]),
        min_keep=mask_config["min_keep"],
    )

    augmentations = images.build_augmentations(data_config["augmentations"], model_config["image_size"], v2)

    train_set = load_clips(config, "train", augmentations)
    loader = torch.utils.data.DataLoader(
        train_set.dataset,
        batch_size=data_config["batch_size"],
        shuffle=True,
        drop_last=True,
        collate_fn=collator,
        num_workers=data_config["num_workers"],
    )

    # context encoder and predictor are trained by gradients; an EMA target encoder isnt.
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


def log_media(
    path: pathlib.Path,
    step: int,
    videos: torch.Tensor,
    context_idx: torch.Tensor,
    target_idx: torch.Tensor,
    tokens: torch.Tensor,
    prediction: torch.Tensor,
    tubelet_size: int,
    prefix: str = "",
) -> None:
    """Logs images of a training step for the viewer, drawn on the first frame of each tubelet of the first two clips.

    Args:
        videos: the batch, [B, 3, T, H, W].
        context_idx, target_idx: one mask type's visible and predicted token indices, [B, K] and [B, M].
        tokens: the target encoder's tokens of the batch, [B, N, D].
        prediction: the predictor's output for that mask type, [B, M, D].
        prefix: goes before each kind of image; V-JEPA 2 gives its phase, whose steps start again.
    """

    frames = videos[:2, :, ::tubelet_size].transpose(1, 2)  # [2, T / tubelet, 3, H, W]
    pictures = to_pixels(frames.flatten(0, 1))
    visualize.log_masked(path, step, pictures, context_idx, [target_idx], tokens, prediction, frames.size(1), prefix)


def train(config: dict[str, Any]) -> VJEPA:
    """Train V-JEPA in a new run directory and save a checkpoint after each epoch.

    Args:
        config: config dict loaded from a yaml file.

    Returns:
        The trained model.
    """

    optimiser_config, logs_config, eval_config = config["optimization"], config["logging"], config["eval"]

    device = training_utils.pick_device(config["runtime"]["device"])
    settings = runtime.setup(device, config["runtime"])
    path = run.start_run(config, device, settings)
    model, optimizer, loader, num_classes = build(config, device)

    # the probe and the media read the training forward pass rather than running the model again.
    target_output, watching = online.watch_target_tokens(model.evaluation_encoder)
    probe = None
    if eval_config["online_probe"]:
        probe = online.OnlineProbe(config["model"]["embedding_dimension"], num_classes, eval_config["probe_lr"], device)
    media_every = logs_config.get("media_every")
    predicted: dict[str, torch.Tensor] = {}
    if media_every:
        # the predictor runs once per mask type, so this holds the last type's output.
        model.predictor.register_forward_hook(lambda module, args, output: predicted.update(tokens=output))

    total_steps = optimiser_config["epochs"] * len(loader)
    if optimiser_config["max_steps"] is not None:
        total_steps = min(total_steps, optimiser_config["max_steps"])

    warmup_steps = max(1, round(total_steps * optimiser_config["warmup_fraction"]))
    # schedules run as if training were schedule_scale times longer then stop.
    schedule_steps = round(total_steps * optimiser_config["schedule_scale"])

    logger.info(
        f"device {device}, {len(cast(Sized, loader.dataset))} videos, {len(loader)} steps per epoch, "
        f"{total_steps} steps, {warmup_steps} warmup steps"
    )

    state = run.load_checkpoint(path)
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if probe is not None:
            probe.load_state_dict(state["probe"])
    runtime.compile_modules(settings, *model.children())
    first_epoch, step = (0, 0) if state is None else (state["epoch"] + 1, state["step"])
    if step >= total_steps or first_epoch >= optimiser_config["epochs"]:
        logger.info("already finished, nothing to run")

    for epoch in range(first_epoch, optimiser_config["epochs"]):
        if step >= total_steps:
            break
        run.seed_epoch(config["run"]["seed"], epoch)
        for videos, labels, context_idxs, target_idxs in loader:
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
            weight_decay = training_utils.warmup_cosine_schedule(
                step,
                schedule_steps,
                warmup_steps=0,
                start=optimiser_config["weight_decay"],
                peak=optimiser_config["weight_decay"],
                end=optimiser_config["final_weight_decay"],
            )

            training_utils.set_lr_and_weight_decay(optimizer, learning_rate, weight_decay)

            # forward pass
            videos = videos.to(device)
            context_idxs = [context_idx.to(device) for context_idx in context_idxs]
            target_idxs = [target_idx.to(device) for target_idx in target_idxs]
            with runtime.autocast(device, settings):
                terms = training_step(model, (videos, labels, context_idxs, target_idxs), step)
            loss = terms.pop("loss")

            # backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # ema update of target encoder
            model.update_target_encoder(ema.momentum_at(step, schedule_steps, *optimiser_config["ema"]))

            if probe is not None:
                probe_loss, probe_acc = probe.step(target_output["tokens"].mean(dim=1), labels.to(device))

            if step % logs_config["log_every"] == 0:
                # check for collapse.
                emb = diagnostics.embedding_diagnostics(model.evaluation_encoder, videos)
                probed = {name: value.item() for name, value in terms.items()}
                if probe is not None:
                    probed |= {"probe_loss": probe_loss.item(), "probe_acc": probe_acc.item()}

                loss_value = loss.item()
                logger.info(
                    f"epoch {epoch} step {step} loss {loss_value:.2f} lr {learning_rate:.2e} "
                    f"wd {weight_decay:.3f} emb_std {emb['emb_std']:.4f} emb_std_min {emb['emb_std_min']:.4f} "
                    f"emb_rank {emb['emb_rank']:.1f}"
                    + "".join(f" {name} {value:.3f}" for name, value in probed.items())
                )
                run.log(
                    path,
                    {
                        "step": step,
                        "epoch": epoch,
                        "loss": loss_value,
                        "lr": learning_rate,
                        "wd": weight_decay,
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
                )

            step += 1

        knn_every = eval_config["knn_every"]
        if knn_every is not None and (epoch + 1) % knn_every == 0:
            train_data, test_data = (load_clips(config, split).dataset for split in SPLITS)
            knn_acc = online.knn_check(model, train_data, test_data, config["data"]["batch_size"], device)
            logger.info(f"epoch {epoch} knn_acc {knn_acc:.4f}")
            # logged as the last step trained and before the checkpoint, so a resume keeps it only if that was saved.
            run.log(path, {"step": step - 1, "epoch": epoch, "knn_acc": knn_acc})

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
            "config": config,
        }
        if probe is not None:
            checkpoint["probe"] = probe.state_dict()
        run.save_checkpoint(path, checkpoint)

    watching.remove()
    return model


def main() -> None:
    """Reads the config and launches training."""

    configure_logging()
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
        video.check_dataset(config["data"]["dataset"])
        images.build_augmentations(config["data"]["augmentations"], config["model"]["image_size"], v2)
        components.check(config)
        if config["eval"]["knn_every"] is not None and not config["data"]["test_fraction"]:
            raise ValueError("eval.knn_every tests on held-out videos, but data.test_fraction is 0.")
        runtime.check(config["runtime"])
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
