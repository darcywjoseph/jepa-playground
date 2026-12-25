"""Train V-JEPA

Usage:
    jepa-playground train vjepa/kinetics400_VJEPA optimization.lr=3e-4 data.fake_data=true
"""

import functools
import logging
import pathlib
from collections.abc import Sequence, Sized
from typing import Any, cast

import torch
from torch import nn
from torchvision.transforms import v2

from jepa_playground import components, runtime, targets, training, variants
from jepa_playground.data import Labelled, images, to_pixels, video
from jepa_playground.eval import visualize
from jepa_playground.masking import tube
from jepa_playground.variants.vjepa.model import VJEPA

logger = logging.getLogger(__name__)

# The frames, over all clips, that collapse is measured on. More would make logging cost over 2% of training. It is
# too few clips for rankme to reach the embedding width, but token_rankme can.
HELD_OUT_FRAMES = 512


def load_clips(
    config: dict[str, Any], split: str, augmentations: Sequence[nn.Module] = (), random_start: bool = False
) -> Labelled:
    """Returns split of data.dataset as clips of model.num_frames frames; centre clips unless random_start."""

    data_config, model_config = config["data"], config["model"]
    return video.load_videos(
        data_config["dataset"],
        data_config["data_dir"],
        split,
        model_config["num_frames"],
        data_config["frameskip"],
        model_config["image_size"],
        data_config["test_fraction"],
        augmentations,
        random_start,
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

    train_set = load_clips(config, "train", augmentations, random_start=True)
    loader = training.train_loader(train_set.dataset, data_config, collator)

    # context encoder and predictor are trained by gradients; an EMA target encoder isnt.
    optimizer = torch.optim.AdamW(
        training.sort_parameter_groups(model.context_encoder, model.predictor), **runtime.adamw_options(device)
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
    tubelet_size: int,
    step: int,
    batch: Sequence[Any],
    tokens: torch.Tensor,
    prediction: torch.Tensor,
    prefix: str = "",
) -> None:
    """Logs images of a training step for the viewer, drawn on the first frame of each tubelet of the first two clips.

    Args:
        batch: (videos [B, 3, T, H, W], labels, context_idxs, target_idxs); the last mask type is the one drawn.
        tokens: the target encoder's tokens of the batch, [B, N, D].
        prediction: the predictor's output for the last mask type, [B, M, D].
        prefix: goes before each kind of image; V-JEPA 2 gives its phase, whose steps start again.
    """

    videos, _, context_idxs, target_idxs = batch
    frames = videos[:2, :, ::tubelet_size].transpose(1, 2)
    pictures = to_pixels(frames.flatten(0, 1))
    visualize.log_masked(
        path, step, pictures, context_idxs[-1], [target_idxs[-1]], tokens, prediction, frames.size(1), prefix
    )


def train(config: dict[str, Any]) -> VJEPA:
    """Train V-JEPA in a new run directory and save a checkpoint after each epoch.

    Args:
        config: config dict loaded from a yaml file.

    Returns:
        The trained model.
    """

    optimiser_config = config["optimization"]

    device, settings, path = training.start(config)
    model, optimizer, loader, num_classes = build(config, device)

    total_steps = training.total_steps(config, loader)
    warmup_steps = training.warmup_steps(total_steps, optimiser_config["warmup_fraction"])
    # schedules run as if training were schedule_scale times longer then stop.
    schedule_steps = round(total_steps * optimiser_config["schedule_scale"])
    logger.info(
        f"device {device}, {len(cast(Sized, loader.dataset))} videos, {len(loader)} steps per epoch, "
        f"{total_steps} steps, {warmup_steps} warmup steps"
    )

    def schedule(step: int) -> tuple[float, float, float]:
        learning_rate, weight_decay = training.set_cosine_schedule(
            optimizer, optimiser_config, step, schedule_steps, warmup_steps
        )
        momentum = training.linear_schedule(step, schedule_steps, *optimiser_config["ema"])
        return learning_rate, weight_decay, momentum

    training.train_masked(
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
        functools.partial(log_media, path, config["model"]["tubelet_size"]),
        held_out_count=HELD_OUT_FRAMES // config["model"]["num_frames"],
    )
    return model


def check(config: dict[str, Any]) -> None:
    """Raises ValueError, in one line, unless the data settings can work: dataset, augmentations and held-out videos."""

    video.check_dataset(config["data"]["dataset"])
    images.build_augmentations(config["data"]["augmentations"], config["model"]["image_size"], v2)
    if config["eval"]["knn_every"] is not None and not config["data"]["test_fraction"]:
        raise ValueError("eval.knn_every tests on held-out videos, but data.test_fraction is 0.")


variants.register("vjepa", variants.Method(build, training_step, load_split, check=check, train=train))

if __name__ == "__main__":
    training.main(__doc__)
