"""Train LeJEPA on the image dataset the config names, CIFAR-10 by default.

Usage:
    jepa-playground train lejepa/cifar10_LeJEPA optimization.lr=1e-3 data.fake_data=true
"""

import contextlib
import functools
import logging
from collections.abc import Sequence
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, default_collate

from jepa_playground import components, runtime, training, variants
from jepa_playground.data import images
from jepa_playground.eval import diagnostics, online, visualize
from jepa_playground.variants.lejepa.model import LeJEPA

logger = logging.getLogger(__name__)


class Views(Dataset):
    """Each item is (views [V, C, H, W], label): V draws of the same item of an augmented dataset."""

    def __init__(self, dataset: Dataset, num_views: int) -> None:
        self.dataset = dataset
        self.num_views = num_views

    def __len__(self) -> int:
        return len(self.dataset)  # type: ignore[arg-type]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        draws = [self.dataset[index] for _ in range(self.num_views)]
        return torch.stack([image for image, _ in draws]), draws[0][1]


def flatten_views(samples: list[tuple[torch.Tensor, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Collates Views items into (views [B * V, C, H, W], labels [B * V]), an image's views next to each other."""

    views, labels = default_collate(samples)
    return views.flatten(0, 1), labels.repeat_interleave(views.size(1))


def build_model(config: dict[str, Any]) -> LeJEPA:
    """Builds LeJEPA from the encoder the config names in model.encoder and the regulariser in the loss section."""

    model_config, loss_config = config["model"], config["loss"]
    encoder = components.build_encoder(
        model_config,
        class_token=model_config["class_token"],
        learned_positions=model_config["learned_positions"],
        drop_path=model_config["drop_path"],
        rescale=False,
    )
    regularizer = components.build_regularizer(loss_config)
    return LeJEPA(
        encoder,
        model_config["embedding_dimension"],
        config["data"]["num_views"],
        model_config["head_dimension"],
        model_config["projector_hidden"],
        model_config["projector_dimension"],
        regularizer,
        loss_config["regularizer_weight"],
    )


def build(
    config: dict[str, Any], device: torch.device, phase: str | None = None
) -> tuple[LeJEPA, torch.optim.Optimizer, DataLoader, int]:
    """Builds the model, its optimiser and the training loader of data.num_views augmented views of each image.

    Args:
        config: config dict loaded from yaml file.
        device: where the model lives.
        phase: unused; LeJEPA trains in one phase.

    Returns:
        (model, optimizer, loader, num_classes). The optimiser's param groups have no learning rate or weight
        decay set yet; the training loop sets both every step. The loader yields
        (views [B * V, 3, H, W], labels [B * V]).
    """

    data_config = config["data"]

    model = build_model(config).to(device)

    image_size = config["model"]["image_size"]
    train_set = images.load_images(
        data_config["dataset"],
        data_config["data_dir"],
        "train",
        image_size,
        images.build_augmentations(data_config["augmentations"], image_size),
        fake=data_config["fake_data"],
    )
    loader = training.train_loader(Views(train_set.dataset, data_config["num_views"]), data_config, flatten_views)

    # every parameter decays, biases and norms too, as in the reference.
    optimizer = training.build_optimizer(device, model, decay_biases_and_norms=True)

    return model, optimizer, loader, train_set.num_classes


def training_step(model: LeJEPA, batch: Sequence[Any], step: int) -> dict[str, torch.Tensor]:
    """Returns {"loss": the loss to backpropagate, and its parts if regularised} for a batch on the model's device.

    Args:
        batch: (views [B * V, 3, H, W], labels [B * V]).
        step: the optimiser step, which seeds the regulariser.
    """

    views, _ = batch
    terms: dict[str, torch.Tensor] = model(views, step)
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
        count = 2 * config["model"]["head_dimension"]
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
            probe = online.OnlineProbe(config["model"]["head_dimension"], num_classes, eval_config["probe_lr"], device)

        total_steps = training.total_steps(config, loader)

        warmup_steps = training.warmup_steps(total_steps, optimiser_config["warmup_fraction"])

        logger.info(f"device {device}, {len(loader)} steps per epoch, {total_steps} steps, {warmup_steps} warmup steps")

        parts: dict[str, training.Stateful] = {"model": model, "optimizer": optimizer}
        if probe is not None:
            parts["probe"] = probe
        knn = functools.partial(training.knn, config, model, images.load_split, batch_size, device, path)
        runtime.compile_modules(settings, *model.children())
        for epoch, step, (views, labels) in training.steps(config, path, loader, parts, device, end_epoch=knn):
            learning_rate, weight_decay = training.set_cosine_schedule(
                optimizer, optimiser_config, step, total_steps, warmup_steps
            )

            signals: dict[str, float] | None = {} if training.diagnostics_due(logs_config, step, total_steps) else None
            loss, terms = training.optimize(
                model, optimizer, training_step, (views, labels), step, device, settings, signals=signals, full=full
            )

            if probe is not None:
                terms["probe_loss"], terms["probe_acc"] = probe.step(head_output["tokens"], labels)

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


variants.register("lejepa", variants.Method(build, training_step, images.load_split, check=images.check, train=train))

if __name__ == "__main__":
    training.main(__doc__)
