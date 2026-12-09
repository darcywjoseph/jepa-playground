"""Train LeWM on an HDF5 file of episodes, the published PushT data by default.

Usage:
    python -m jepa_playground.variants.lewm.train <config.yaml> data.path=data/pusht_expert_train.h5

Differences from the official code (github.com/lucas-maes/le-wm):
    - Ten epochs, as the paper says; the official config trains for 100.
    - A tenth of the episodes are held out of training and evaluation starts from those. The official code holds
      out a tenth of the windows, for a validation loss, and evaluates from states of the whole file.
    - Actions are normalised inside the model, which stores their mean and spread, not in the data pipeline.

The learning rate moves once an epoch along a schedule measured in steps, as in the official code, so it stays far
below optimization.lr. optimization.schedule_interval=step follows the schedule step by step instead.
"""

import argparse
import functools
import logging
import pathlib
from collections.abc import Sequence
from typing import Any

import torch
from torch.utils.data import DataLoader, default_collate

from jepa_playground import components, configure_logging, regularizers, run, runtime
from jepa_playground.config import load_config
from jepa_playground.data import to_pixels
from jepa_playground.data.episodes import Episodes, EpisodeSubset, load_episodes, split_episodes
from jepa_playground.eval import diagnostics, online, visualize
from jepa_playground.utils import training_utils
from jepa_playground.variants.lewm.model import LeWM

logger = logging.getLogger(__name__)

FAKE_EPISODES, FAKE_LENGTH = 6, 40


def all_episodes(config: dict[str, Any], num_steps: int, frameskip: int, keys: Sequence[str] | None) -> Episodes:
    """Returns the windows of every episode of data.path, or of a few episodes of noise for data.fake_data."""

    data_config, model_config = config["data"], config["model"]
    if not data_config["fake_data"]:
        episodes: Episodes = load_episodes(data_config["path"], num_steps, frameskip, keys)  # type: ignore[assignment]
        return episodes
    generator = torch.Generator().manual_seed(0)
    size, action_dimension = model_config["image_size"], model_config["action_dimension"]
    fake = [
        {
            "pixels": torch.randint(0, 256, (FAKE_LENGTH, size, size, 3), generator=generator, dtype=torch.uint8),
            "action": torch.randn(FAKE_LENGTH, action_dimension, generator=generator),
            "state": torch.randn(FAKE_LENGTH, 4, generator=generator),
        }
        for _ in range(FAKE_EPISODES)
    ]
    return Episodes.from_episodes(fake, num_steps, frameskip)


def split(config: dict[str, Any], episodes: Episodes) -> tuple[EpisodeSubset, EpisodeSubset]:
    """Returns the training windows and the held-out ones, split by episode with the run's seed."""

    return split_episodes(episodes, config["data"]["test_fraction"], config["run"]["seed"])


def held_out_episodes(config: dict[str, Any], num_steps: int, frameskip: int = 1) -> EpisodeSubset:
    """Returns windows over the episodes the run held out of training, with every column of the file."""

    return split(config, all_episodes(config, num_steps, frameskip, None))[1]


def collate(windows: list[dict[str, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (frames uint8 [B, T, 3, H, W], actions [B, T, A]) from a list of windows."""

    batch = default_collate(windows)
    return batch["pixels"].movedim(-1, -3), batch["action"]


def build_model(config: dict[str, Any]) -> LeWM:
    """Builds LeWM from the encoder the config names in model.encoder and the regulariser in the loss section."""

    model_config, loss_config = config["model"], config["loss"]
    encoder = components.lookup(components.ENCODERS, model_config["encoder"], "model.encoder")(
        image_size=model_config["image_size"],
        patch_size=model_config["patch_size"],
        embedding_dimension=model_config["embedding_dimension"],
        depth=model_config["depth"],
        num_heads=model_config["num_heads"],
        norm_eps=model_config["norm_eps"],
        class_token=True,
        learned_positions=True,
        rescale=False,
    )
    regularizer = components.lookup(components.REGULARIZERS, loss_config["regularizer"], "loss.regularizer")
    if regularizer is regularizers.sigreg:
        regularizer = functools.partial(regularizers.sigreg, projections=loss_config["sigreg_projections"])
    return LeWM(
        encoder,
        model_config["embedding_dimension"],
        model_config["action_dimension"] * config["data"]["frameskip"],
        model_config["history_size"],
        model_config["projector_hidden"],
        model_config["predictor_depth"],
        model_config["predictor_heads"],
        model_config["predictor_head_dimension"],
        model_config["predictor_mlp_dimension"],
        model_config["predictor_dropout"],
        regularizer,
        loss_config["regularizer_weight"],
        action_block=config["data"]["frameskip"],
    )


def build(
    config: dict[str, Any], device: torch.device, phase: str | None = None
) -> tuple[LeWM, torch.optim.Optimizer, DataLoader]:
    """Builds the model, its optimiser and the loader of training windows.

    Args:
        config: config dict loaded from yaml file.
        device: where the model lives.
        phase: unused; LeWM trains in one phase.

    Returns:
        (model, optimizer, loader). The optimiser's param group has no learning rate or weight decay set yet; the
        training loop sets both every step. The loader yields (frames uint8 [B, T, 3, H, W], actions [B, T, A])
        with T = model.history_size + 1.
    """

    data_config = config["data"]
    model = build_model(config).to(device)

    episodes = all_episodes(config, model.history_size + 1, data_config["frameskip"], ["pixels", "action"])
    # measured over the whole file, as the official code does.
    model.action_mean.copy_(episodes.action_mean)
    model.action_std.copy_(episodes.action_std)
    loader = DataLoader(
        split(config, episodes)[0],
        batch_size=data_config["batch_size"],
        shuffle=True,
        drop_last=True,
        collate_fn=collate,
        num_workers=data_config["num_workers"],
    )

    # every parameter decays, biases and norms too, as in the official code.
    optimizer = torch.optim.AdamW(
        [{"params": list(model.parameters()), "decay": True}], **runtime.adamw_options(device)
    )
    return model, optimizer, loader


def load_world_model(config: dict[str, Any], checkpoint: dict[str, Any], device: torch.device) -> LeWM:
    """Returns the frozen model a checkpoint of this variant holds, ready to plan with."""

    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.requires_grad_(False).eval()


def training_step(model: LeWM, batch: Sequence[Any], step: int) -> dict[str, torch.Tensor]:
    """Returns {"loss": the loss to backpropagate, and its parts if regularised} for a batch on the model's device.

    Args:
        batch: (frames [B, T, 3, H, W], actions [B, T, A]).
        step: the optimiser step, which seeds the regulariser.
    """

    frames, actions = batch
    terms: dict[str, torch.Tensor] = model(frames, actions, step)
    return terms


def train(config: dict[str, Any]) -> LeWM:
    """Trains LeWM in a new run directory and saves a checkpoint after each epoch."""

    optimiser_config, logs_config = config["optimization"], config["logging"]

    device = training_utils.pick_device(config["runtime"]["device"])
    settings = runtime.setup(device, config["runtime"])
    path = run.start_run(config, device, settings)
    model, optimizer, loader = build(config, device)

    total_steps = optimiser_config["epochs"] * len(loader)
    if optimiser_config["max_steps"] is not None:
        total_steps = min(total_steps, optimiser_config["max_steps"])
    warmup_steps = max(1, int(total_steps * optimiser_config["warmup_fraction"]))

    logger.info(f"device {device}, {len(loader)} steps per epoch, {total_steps} steps, {warmup_steps} warmup steps")

    state = run.load_checkpoint(path)
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    runtime.compile_modules(settings, *model.children())
    # the diagnostics read the latents of the training forward pass instead of encoding again.
    latents: dict[str, torch.Tensor] = {}
    hooks = [model.projector.register_forward_hook(lambda _module, _inputs, output: latents.update(tokens=output))]
    media_every = logs_config.get("media_every")
    if media_every:
        encoder_output, watching = online.watch_target_tokens(model.encoder)
        hooks.append(watching)
    first_epoch, step = (0, 0) if state is None else (state["epoch"] + 1, state["step"])
    if step >= total_steps or first_epoch >= optimiser_config["epochs"]:
        logger.info("already finished, nothing to run")

    for epoch in range(first_epoch, optimiser_config["epochs"]):
        if step >= total_steps:
            break
        run.seed_epoch(config["run"]["seed"], epoch)
        for frames, actions in loader:
            if step >= total_steps:
                break

            learning_rate = training_utils.warmup_cosine_schedule(
                epoch if optimiser_config["schedule_interval"] == "epoch" else step,
                total_steps,
                warmup_steps,
                optimiser_config["start_lr"],
                optimiser_config["lr"],
                optimiser_config["final_lr"],
            )
            weight_decay = optimiser_config["weight_decay"]
            training_utils.set_lr_and_weight_decay(optimizer, learning_rate, weight_decay)

            frames, actions = frames.to(device), actions.to(device)
            with runtime.autocast(device, settings):
                terms = training_step(model, (frames, actions), step)
            loss = terms.pop("loss")

            optimizer.zero_grad()
            loss.backward()
            if optimiser_config["grad_clip"] is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), optimiser_config["grad_clip"])
            optimizer.step()

            if step % logs_config["log_every"] == 0:
                # check for training collapse
                embeddings = latents["tokens"].detach().float()
                std, std_min = diagnostics.feature_std(embeddings)
                emb = {"emb_std": std, "emb_std_min": std_min, "emb_rank": diagnostics.effective_rank(embeddings)}
                parts = {name: value.item() for name, value in terms.items()}

                loss_value = loss.item()
                logger.info(
                    f"epoch {epoch} step {step} loss {loss_value:.4f} lr {learning_rate:.2e} "
                    f"emb_std {emb['emb_std']:.4f} emb_std_min {emb['emb_std_min']:.4f} emb_rank {emb['emb_rank']:.1f}"
                    + "".join(f" {name} {value:.4f}" for name, value in parts.items())
                )
                run.log(path, {"step": step, "epoch": epoch, "loss": loss_value, "lr": learning_rate, **emb, **parts})

            if media_every and step % media_every == 0:
                # the frames of the first windows, each with its patch tokens; the class token comes first.
                pictures = to_pixels(frames.flatten(0, 1)[: visualize.SHOWN])
                visualize.log_patch_features(path, step, pictures, encoder_output["tokens"][:, 1:])
                visualize.log_spectrum(path, step, latents["tokens"])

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

    for hook in hooks:
        hook.remove()
    return model


def main() -> None:
    """Reads config and launch training."""

    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "config", help="Path to a YAML config, e.g. jepa_playground/variants/lewm/configs/pusht_LeWM.yaml"
    )
    parser.add_argument(
        "overrides", nargs="*", help="config values to replace, as section.key=value, e.g. optimization.lr=1e-4"
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config, args.overrides)
        components.check(config)
        runtime.check(config["runtime"])
        interval, data_path = config["optimization"]["schedule_interval"], config["data"]["path"]
        if interval not in ("epoch", "step"):
            raise ValueError(f"optimization.schedule_interval is {interval!r}; use epoch or step.")
        run.check_resume(config)
        if not config["data"]["fake_data"] and not pathlib.Path(data_path).is_file():
            raise ValueError(f"data.path is {data_path!r}, which is not a file. Give an HDF5 episode file.")
    except ValueError as error:
        parser.error(str(error))

    try:
        train(config)
    except (FileExistsError, FileNotFoundError, ImportError, ValueError) as error:
        parser.error(str(error))
    print(f"saved {run.run_dir(config) / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
