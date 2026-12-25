"""Train LeJEPA on the image dataset the config names, CIFAR-10 by default.

Usage:
    jepa-playground train lejepa/cifar10_LeJEPA optimization.lr=1e-3 data.fake_data=true
"""

import contextlib
import functools
import logging
from typing import Any, cast

import torch
from torch import nn
from torch.utils.data import DataLoader

from jepa_playground import components, runtime, targets, training, variants
from jepa_playground.data import images
from jepa_playground.encoder import init_weights
from jepa_playground.eval import diagnostics, online, visualize
from jepa_playground.variants.lejepa.model import LeJEPA
from jepa_playground.views import Batch

logger = logging.getLogger(__name__)


def build_model(config: dict[str, Any]) -> LeJEPA:
    """Builds LeJEPA from the parts the config names in the model and loss sections."""

    model_config = config["model"]
    pool = components.lookup(components.POOLS, model_config["pool"], "model.pool")
    encoder = components.build_encoder(
        model_config,
        class_token=pool.needs_class_token,
        learned_positions=model_config["learned_positions"],
        drop_path=model_config["drop_path"],
        rescale=False,
    )
    head = nn.Linear(model_config["embedding_dimension"], model_config["linear_head_dimension"])
    init_weights(head)
    # the projector and the predictor come after the head, so they get embeddings of its width.
    after_head = {**model_config, "embedding_dimension": model_config["linear_head_dimension"]}
    projector = components.build_projector(after_head)
    predictor = components.build_predictor(after_head, encoder)
    num_views = components.build_views(config["views"], encoder.grid_size).num_views
    return LeJEPA(encoder, head, projector, num_views, pool, predictor, **components.build_loss(config["loss"]))


def build(
    config: dict[str, Any], device: torch.device, phase: str | None = None
) -> tuple[LeJEPA, torch.optim.Optimizer, DataLoader, int]:
    """Builds the model, its optimiser and the training loader of data.dataset, in the views views.type makes.

    Args:
        config: config dict loaded from yaml file.
        device: where the model lives.
        phase: unused; LeJEPA trains in one phase.

    Returns:
        (model, optimizer, loader, num_classes). The optimiser's param groups have no learning rate or weight
        decay set yet; the training loop sets both every step. The loader yields a `views.Batch` of
        [B * V, 3, H, W] views.
    """

    data_config = config["data"]

    model = build_model(config).to(device)

    view_maker = components.build_views(config["views"], cast(int, model.encoder.grid_size))
    image_size = config["model"]["image_size"]
    train_set = images.load_images(
        data_config["dataset"],
        data_config["data_dir"],
        "train",
        image_size,
        images.build_augmentations(data_config["augmentations"], image_size),
        fake=data_config["fake_data"],
    )
    loader = training.train_loader(view_maker.wrap(train_set.dataset), data_config, view_maker)

    # every parameter decays, biases and norms too, as in the reference.
    optimizer = training.build_optimizer(device, model, decay_biases_and_norms=True)

    return model, optimizer, loader, train_set.num_classes


def training_step(model: LeJEPA, batch: Batch, step: int) -> dict[str, torch.Tensor]:
    """Returns {"loss": the loss to backpropagate, and its parts if regularised} for a batch on the model's device.

    Args:
        step: the optimiser step, which seeds the regulariser.
    """

    terms: dict[str, torch.Tensor] = model(batch.inputs, step)
    return terms


def train(config: dict[str, Any]) -> LeJEPA:
    """train LeJEPA in a new run directory + save checkpoints at each epoch.

    Args:
        config: config dict loaded from yaml file.

    Returns:
        Final trained model.
    """

    optimiser_config, logs_config, eval_config = config["optimization"], config["logging"], config["eval"]

    device, settings, path = training.start(config)
    model, optimizer, loader, num_classes = build(config, device)
    batch_size = config["data"]["batch_size"]
    full = logs_config["diagnostics"] == "full"
    if logs_config["diagnostics_every"]:
        count = 2 * config["model"]["linear_head_dimension"]
        held_out_images = (training.held_out_inputs(config, images.load_split, count),)

    with contextlib.ExitStack() as hooks:
        # the probe reads the embeddings of the training forward pass instead of encoding again.
        head_output, watching = online.watch_target_tokens(model.head)
        hooks.enter_context(watching)
        media_every = logs_config["media_every"]
        if media_every:
            held_out = visualize.held_out(images.load_split(config, "test").dataset).to(device)
            held_out_pictures = images.unnormalize(held_out, config["data"]["dataset"])
        probe = None
        if eval_config["online_probe"]:
            width = config["model"]["linear_head_dimension"]
            probe = online.OnlineProbe(width, num_classes, eval_config["probe_lr"], device)

        total_steps = training.total_steps(config, loader)

        warmup_steps = training.warmup_steps(total_steps, optimiser_config["warmup_fraction"])

        logger.info(f"device {device}, {len(loader)} steps per epoch, {total_steps} steps, {warmup_steps} warmup steps")

        parts: dict[str, training.Stateful] = {"model": model, "optimizer": optimizer}
        if probe is not None:
            parts["probe"] = probe
        knn = functools.partial(training.knn, config, model, images.load_split, batch_size, device, path)
        runtime.compile_modules(settings, *model.children())
        for epoch, step, batch in training.steps(config, path, loader, parts, device, end_epoch=knn):
            learning_rate, weight_decay = training.set_cosine_schedule(
                optimizer, optimiser_config, step, total_steps, warmup_steps
            )

            signals: dict[str, float] | None = {} if training.diagnostics_due(logs_config, step, total_steps) else None
            loss, terms = training.optimize(
                model, optimizer, training_step, batch, step, device, settings, signals=signals, full=full
            )

            if probe is not None:
                terms["probe_loss"], terms["probe_acc"] = probe.step(head_output["tokens"], batch.labels)

            if media_every and step % media_every == 0:
                visualize.log_held_out_features(path, step, model.encoder, held_out, held_out_pictures)
                visualize.log_spectrum(path, step, head_output["tokens"])

            if step % logs_config["log_every"] == 0:
                training.log_step(path, epoch, step, loss, learning_rate, terms, weight_decay)

            # after the images, because this forward pass overwrites head_output.
            if signals is not None:
                pooled: dict[str, torch.Tensor] | None = {} if full else None
                metrics = diagnostics.collapse_metrics(model, held_out_images, batch_size, device, pooled)
                training.log_diagnostics(path, epoch, step, {**metrics, **signals}, pooled=pooled)

    return model


def check(config: dict[str, Any]) -> None:
    """Raises ValueError, in one line, for data settings, views, a predictor or a target that cannot work."""

    images.check(config)
    components.check_augmented(config)
    target = config["loss"]["target"]
    if targets.TARGETS[target].copies:
        raise ValueError(
            f"loss.target is {target!r}, but this method keeps no EMA copy of its encoder. Use stopgrad or backprop."
        )


variants.register("lejepa", variants.Method(build, training_step, images.load_split, check=check, train=train))

if __name__ == "__main__":
    training.main(__doc__)
