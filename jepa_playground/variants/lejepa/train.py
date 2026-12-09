"""Train LeJEPA on the image dataset the config names, CIFAR-10 by default.

Usage:
    python -m jepa_playground.variants.lejepa.train <config.yaml> optimization.lr=1e-3 data.fake_data=true
"""

import argparse
import functools
import logging
from collections.abc import Sequence
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, default_collate

from jepa_playground import components, configure_logging, fit, run, runtime
from jepa_playground.config import load_config
from jepa_playground.data import Labelled, images
from jepa_playground.eval import diagnostics, online, visualize
from jepa_playground.utils import training_utils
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


def load_split(config: dict[str, Any], split: str, phase: str | None = None) -> Labelled:
    """Returns split of data.dataset without augmentation, for evaluation; phase is unused."""

    data_config = config["data"]
    return images.load_images(
        data_config["dataset"],
        data_config["data_dir"],
        split,
        config["model"]["image_size"],
        fake=data_config["fake_data"],
    )


def build_model(config: dict[str, Any]) -> LeJEPA:
    """Builds LeJEPA from the encoder the config names in model.encoder and the regulariser in the loss section."""

    model_config, loss_config = config["model"], config["loss"]
    encoder = components.lookup(components.ENCODERS, model_config["encoder"], "model.encoder")(
        image_size=model_config["image_size"],
        patch_size=model_config["patch_size"],
        embedding_dimension=model_config["embedding_dimension"],
        depth=model_config["depth"],
        num_heads=model_config["num_heads"],
        class_token=model_config["class_token"],
        learned_positions=model_config["learned_positions"],
        drop_path=model_config["drop_path"],
        rescale=False,
    )
    regularizer = components.lookup(components.REGULARIZERS, loss_config["regularizer"], "loss.regularizer")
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
    loader = DataLoader(
        Views(train_set.dataset, data_config["num_views"]),
        batch_size=data_config["batch_size"],
        shuffle=True,
        drop_last=True,
        collate_fn=flatten_views,
        num_workers=data_config["num_workers"],
    )

    # every parameter decays, biases and norms too, as in the reference.
    optimizer = torch.optim.AdamW(
        [{"params": list(model.parameters()), "decay": True}], **runtime.adamw_options(device)
    )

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

    device, settings, path = fit.start(config)
    model, optimizer, loader, num_classes = build(config, device)

    # the probe and the diagnostics read the embeddings of the training forward pass instead of encoding again.
    head_output, watching = online.watch_target_tokens(model.head)
    media_every = logs_config.get("media_every")
    if media_every:
        held_out = visualize.held_out(load_split(config, "test").dataset).to(device)
        held_out_pictures = images.unnormalize(held_out, config["data"]["dataset"])
    probe = None
    if eval_config["online_probe"]:
        probe = online.OnlineProbe(config["model"]["head_dimension"], num_classes, eval_config["probe_lr"], device)

    total_steps = fit.total_steps(config, loader)

    warmup_steps = max(1, round(total_steps * optimiser_config["warmup_fraction"]))

    logger.info(f"device {device}, {len(loader)} steps per epoch, {total_steps} steps, {warmup_steps} warmup steps")

    parts: dict[str, fit.Stateful] = {"model": model, "optimizer": optimizer}
    if probe is not None:
        parts["probe"] = probe
    knn = functools.partial(fit.knn, config, model, load_split, config["data"]["batch_size"], device, path)
    runtime.compile_modules(settings, *model.children())
    for epoch, step, (views, labels) in fit.steps(config, path, loader, parts, end_epoch=knn):
        learning_rate = training_utils.warmup_cosine_schedule(
            step,
            total_steps,
            warmup_steps,
            optimiser_config["start_lr"],
            optimiser_config["lr"],
            optimiser_config["final_lr"],
        )
        weight_decay = optimiser_config["weight_decay"]
        training_utils.set_lr_and_weight_decay(optimizer, learning_rate, weight_decay)

        # forward pass
        views = views.to(device)
        with runtime.autocast(device, settings):
            terms = training_step(model, (views, labels), step)
        loss = terms.pop("loss")

        # backprop
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if probe is not None:
            probe_loss, probe_acc = probe.step(head_output["tokens"], labels.to(device))

        if step % logs_config["log_every"] == 0:
            # check for training collapse
            embeddings = head_output["tokens"].detach().float()
            std, std_min = diagnostics.feature_std(embeddings)
            emb = {"emb_std": std, "emb_std_min": std_min, "emb_rank": diagnostics.effective_rank(embeddings)}
            probed = {name: value.item() for name, value in terms.items()}
            if probe is not None:
                probed |= {"probe_loss": probe_loss.item(), "probe_acc": probe_acc.item()}

            loss_value = loss.item()
            logger.info(
                f"epoch {epoch} step {step} loss {loss_value:.2f} lr {learning_rate:.2e} "
                f"wd {weight_decay:.3f} emb_std {emb['emb_std']:.4f} emb_std_min {emb['emb_std_min']:.4f} "
                f"emb_rank {emb['emb_rank']:.1f}" + "".join(f" {name} {value:.3f}" for name, value in probed.items())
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
            visualize.log_held_out_features(path, step, model.encoder, held_out, held_out_pictures)
            visualize.log_spectrum(path, step, head_output["tokens"])

    watching.remove()
    return model


def main() -> None:
    """Reads config and launch training."""

    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "config", help="Path to a YAML config, e.g. jepa_playground/variants/lejepa/configs/cifar10_LeJEPA.yaml"
    )
    parser.add_argument(
        "overrides", nargs="*", help="config values to replace, as section.key=value, e.g. optimization.lr=1e-3"
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config, args.overrides)
        images.check_dataset(config["data"]["dataset"])
        images.build_augmentations(config["data"]["augmentations"], config["model"]["image_size"])
        components.check(config)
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
