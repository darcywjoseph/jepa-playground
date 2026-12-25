"""Train I-JEPA on the image dataset the config names, CIFAR-10 by default.

Usage:
    jepa-playground train ijepa/cifar10_IJEPA optimization.lr=3e-4 data.fake_data=true

Note:
    - warmup 5% of training run rather than fixed at 15 epochs.
    - no weight decay on biases or LayerNorm weights -
        this is done in the official code base but not referenced in the paper.
    - the loss is smooth L1 averaged over every element, as in the official code base.
        The paper states a squared L2 distance.
"""

import logging
from typing import Any, cast

import torch

from jepa_playground import components, training, variants, views
from jepa_playground.data import images
from jepa_playground.eval import visualize
from jepa_playground.jepa import JEPA, training_step

logger = logging.getLogger(__name__)


def build_model(config: dict[str, Any]) -> JEPA:
    """Builds I-JEPA from the parts the config names in the model and loss sections."""

    model_config = config["model"]
    encoder = components.build_encoder(model_config)
    projector = components.build_projector(model_config)
    predictor = components.build_predictor(model_config, encoder)
    return JEPA(encoder, predictor, projector=projector, **components.build_loss(config["loss"]))


def build(
    config: dict[str, Any], device: torch.device, phase: str | None = None
) -> tuple[JEPA, torch.optim.Optimizer, torch.utils.data.DataLoader, int]:
    """Builds the model, its optimiser and the training loader of data.dataset, masked in blocks.

    Args:
        config: config dict loaded from yaml file.
        device: where the model lives.
        phase: unused; I-JEPA trains in one phase.

    Returns:
        (model, optimizer, loader, num_classes). The optimiser's param groups have no learning rate or weight
        decay set yet; the training loop sets both every step. The loader yields a `views.Batch` of images.
    """

    data_config, mask_config = config["data"], config["mask"]

    model = build_model(config).to(device)

    view_maker = views.MultiBlockViews(
        cast(int, model.context_encoder.grid_size),
        num_target_blocks=mask_config["num_target_blocks"],
        target_scale=mask_config["target_scale"],
        target_aspect_ratio=mask_config["target_aspect_ratio"],
        context_scale=mask_config["context_scale"],
        min_keep=mask_config["min_keep"],
    )
    image_size = config["model"]["image_size"]
    train_set = images.load_images(
        data_config["dataset"],
        data_config["data_dir"],
        "train",
        image_size,
        images.build_augmentations(data_config["augmentations"], image_size),
        fake=data_config["fake_data"],
    )
    loader = training.train_loader(train_set.dataset, data_config, view_maker)

    # context_encoder, projector and predictor trained via gradients. their EMA copies arent.
    optimizer = training.build_optimizer(device, model.context_encoder, model.projector, model.predictor)

    return model, optimizer, loader, train_set.num_classes


def train(config: dict[str, Any]) -> JEPA:
    """train I-JEPA in a new run directory + save checkpoints at each epoch.

    Args:
        config: config dict loaded from yaml file.

    Returns:
        Final trained model.
    """

    optimiser_config = config["optimization"]

    device, settings, path = training.start(config)
    model, optimizer, loader, num_classes = build(config, device)

    total_steps = training.total_steps(config, loader)
    warmup_steps = training.warmup_steps(total_steps, optimiser_config["warmup_fraction"])
    logger.info(f"device {device}, {len(loader)} steps per epoch, {total_steps} steps, {warmup_steps} warmup steps")

    def schedule(step: int) -> tuple[float, float, float]:
        learning_rate, weight_decay = training.set_cosine_schedule(
            optimizer, optimiser_config, step, total_steps, warmup_steps
        )
        return learning_rate, weight_decay, training.linear_schedule(step, total_steps, *optimiser_config["ema"])

    dataset = config["data"]["dataset"]
    if config["logging"]["media_every"]:
        held_out = visualize.held_out(images.load_split(config, "test").dataset).to(device)
        held_out_pictures = images.unnormalize(held_out, dataset)

    def log_media(
        step: int, batch: views.Batch, tokens: torch.Tensor, target: torch.Tensor, prediction: torch.Tensor
    ) -> None:
        context_idx, target_idxs = batch.masks[-1]
        pictures = images.unnormalize(batch.inputs[: visualize.SHOWN], dataset)
        visualize.log_masked(
            path, step, pictures, context_idx, target_idxs, tokens, target, prediction, patch_features=False
        )
        visualize.log_held_out_features(path, step, model.evaluation_encoder, held_out, held_out_pictures)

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
        images.load_split,
        schedule,
        log_media,
    )
    return model


def check(config: dict[str, Any]) -> None:
    """Raises ValueError, in one line, for data settings, a predictor or a regulariser input that cannot work."""

    images.check(config)
    components.check_predictor(config["model"], "positions")
    components.check_regularizer_input(config["loss"])


variants.register("ijepa", variants.Method(build, training_step, images.load_split, check=check, train=train))

if __name__ == "__main__":
    training.main(__doc__)
