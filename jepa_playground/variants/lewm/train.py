"""Train LeWM on a Lance dataset of episodes, the published PushT data by default.

Usage:
    jepa-playground train lewm/pusht_LeWM data.path=data/pusht_expert_train.lance

Differences from the official code (github.com/lucas-maes/le-wm):
    - Ten epochs, as the paper says; the official config trains for 100.
    - About a tenth of the episodes are held out of training and evaluation starts from those. The official code holds
      out a tenth of the windows, for a validation loss, and evaluates from states of the whole file.
    - Actions are normalised inside the model, which stores their mean and spread, not in the data pipeline.
    - A window may end on the last row of its episode, with NaN for the actions past it. The official data code
      leaves those windows out, up to frameskip - 1 per episode.

The learning rate moves every step, as in the official code.
"""

import contextlib
import functools
import logging
import math
import pathlib
from collections.abc import Sequence
from typing import Any, cast

import torch
from torch.utils.data import DataLoader

from jepa_playground import components, envs, runtime, training, variants
from jepa_playground.data import hold_out, to_pixels
from jepa_playground.data.episodes import (
    WORKER_START_METHOD,
    Episodes,
    EpisodeSubset,
    check_format,
    load_episodes,
)
from jepa_playground.eval import diagnostics, online, visualize, world
from jepa_playground.variants.lewm.model import LeWM, from_official
from jepa_playground.views import Batch

logger = logging.getLogger(__name__)

FAKE_EPISODES, FAKE_LENGTH = 6, 40
ACTION_WINDOWS = 24  # held-out windows the action signals are measured on; 64 would cost TwoRoom over 2% of training


def fake_episodes(config: dict[str, Any], count: int, num_steps: int, frameskip: int, seed: int) -> Episodes:
    """Returns the windows of count episodes of noise, with the image size and actions of the config.

    An episode is FAKE_LENGTH steps long, or as long as two windows if that is more.
    """

    size, action_dimension = config["model"]["image_size"], config["model"]["action_dimension"]
    length = max(FAKE_LENGTH, 2 * num_steps * frameskip)
    generator = torch.Generator().manual_seed(seed)
    episodes = [
        {
            "pixels": torch.randint(0, 256, (length, size, size, 3), generator=generator, dtype=torch.uint8),
            "action": torch.randn(length, action_dimension, generator=generator),
            "state": torch.randn(length, 4, generator=generator),
        }
        for _ in range(count)
    ]
    return Episodes.from_episodes(episodes, num_steps, frameskip)


def all_episodes(config: dict[str, Any], num_steps: int, frameskip: int, keys: Sequence[str] | None) -> Episodes:
    """Returns the windows of every episode of data.path, or of a few episodes of noise for data.fake_data."""

    if not config["data"]["fake_data"]:
        return load_episodes(config["data"]["path"], num_steps, frameskip, keys)
    return fake_episodes(config, FAKE_EPISODES, num_steps, frameskip, seed=0)


def split(config: dict[str, Any], episodes: Episodes) -> tuple[EpisodeSubset, EpisodeSubset]:
    """Returns the training windows and the held-out ones, each episode placed by data.split_seed and its id alone.

    About data.test_fraction of the episodes are held out. One stays on its side when others are added or deleted, so a
    run is still evaluated on episodes it never saw.

    Of fake data, whose few episodes hold out too little for the diagnostics of a large model, the held-out windows
    may be of more episodes, made for the purpose. The training windows are the same either way.

    Raises:
        ValueError: if no episode is left to train on, or none is held out though data.test_fraction is not 0.
    """

    data_config, every = config["data"], episodes.episodes
    test_fraction, seed = data_config["test_fraction"], data_config["split_seed"]
    chosen = hold_out([f"{seed}_{episode}" for episode in every.tolist()], test_fraction)
    training_windows, held_out = EpisodeSubset(episodes, every[~chosen]), EpisodeSubset(episodes, every[chosen])
    if data_config["fake_data"] and test_fraction:
        needed = max(2, math.ceil(collapse_frames(config) / FAKE_LENGTH))
        if len(held_out.episodes) < needed:
            more = fake_episodes(config, needed, episodes.num_steps, episodes.frameskip, seed=1)
            held_out = EpisodeSubset(more, more.episodes)
    if chosen.all() or (test_fraction and not len(held_out.episodes)):
        raise ValueError(
            f"data.test_fraction={test_fraction} with data.split_seed={seed} holds out {int(chosen.sum())} of "
            f"{len(every)} episodes: change either, or add episodes."
        )
    return training_windows, held_out


def collapse_frames(config: dict[str, Any]) -> int:
    """Returns how many held-out frames a run measures collapse on, if the data has as many."""

    return 2 * components.projected_dimension(config["model"])


def held_out_episodes(config: dict[str, Any], num_steps: int, frameskip: int = 1) -> EpisodeSubset:
    """Returns windows over the episodes the run held out of training, with every column of the file."""

    return split(config, all_episodes(config, num_steps, frameskip, None))[1]


def conditioning(config: dict[str, Any]) -> dict[str, int]:
    """Returns the width of each column of a window the predictor is given: the actions between two frames."""

    return {"action": config["model"]["action_dimension"] * config["data"]["frameskip"]}


def build_model(config: dict[str, Any]) -> LeWM:
    """Builds LeWM from the parts the config names in the views, model and loss sections."""

    model_config, columns = config["model"], conditioning(config)
    pool = components.lookup(components.POOLS, model_config["pool"], "model.pool")
    encoder = components.build_encoder(
        model_config,
        norm_eps=model_config["norm_eps"],
        class_token=pool.needs_class_token,
        learned_positions=True,
        rescale=False,
    )
    # the predictor never sees the last frame of a window.
    history_size = components.build_views(config["views"], encoder.grid_size, conditioning=columns).num_frames - 1
    projector = components.build_projector(model_config)
    predictor = components.build_predictor(
        model_config, encoder, action_dimension=columns["action"], history_size=history_size
    )
    return LeWM(
        encoder,
        projector,
        predictor,
        columns["action"],
        history_size,
        pool,
        **components.build_loss(config["loss"]),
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
        training loop sets both every step. The loader yields a `views.Batch` of windows [B, T, 3, H, W], whose
        conditioning is the actions [B, T - 1, A].
    """

    data_config = config["data"]
    model = build_model(config).to(device)

    grid_size = cast(int, model.encoder.grid_size)
    view_maker = components.build_views(config["views"], grid_size, conditioning=conditioning(config))
    episodes = all_episodes(config, view_maker.num_frames, data_config["frameskip"], ["pixels", "action"])
    # measured over the whole file, as the official code does.
    model.action_mean.copy_(episodes.action_mean)
    model.action_std.copy_(episodes.action_std)
    windows = view_maker.wrap(split(config, episodes)[0])
    loader = training.train_loader(windows, data_config, view_maker, WORKER_START_METHOD)

    # every parameter decays, biases and norms too, as in the official code.
    optimizer = training.build_optimizer(device, model, decay_biases_and_norms=True)
    return model, optimizer, loader


def load_world_model(config: dict[str, Any], checkpoint: dict[str, Any], device: torch.device) -> LeWM:
    """Returns the frozen model a checkpoint of this variant holds, ready to plan with."""

    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.requires_grad_(False).eval()


def import_weights(config: dict[str, Any], folder: pathlib.Path) -> dict[str, torch.Tensor]:
    """Returns the state of the config's model with the authors' weights.pt in folder and the actions of data.path.

    Raises:
        ValueError: in one line, for weights of a model of another shape.
    """

    model = build_model(config)
    episodes = all_episodes(config, model.history_size + 1, config["data"]["frameskip"], ["action"])
    model.action_mean.copy_(episodes.action_mean)
    model.action_std.copy_(episodes.action_std)

    file, expected = folder / "weights.pt", model.state_dict()
    weights = from_official(torch.load(file, map_location="cpu", weights_only=True))
    weights |= {name: expected[name] for name in ("action_mean", "action_std")}
    for name in [*expected, *weights]:
        found, wanted = (list(each[name].shape) if name in each else "missing" for each in (weights, expected))
        if found != wanted:
            raise ValueError(f"{file} does not fit the config: {name} is {found} in the file, {wanted} in the model.")
    model.load_state_dict(weights)
    return model.state_dict()


def training_step(model: LeWM, batch: Batch, step: int) -> dict[str, torch.Tensor]:
    """Returns {"loss": the loss to backpropagate, and its parts} for a batch on the model's device.

    Args:
        step: the optimiser step, which seeds the regulariser.
    """

    terms: dict[str, torch.Tensor] = model(batch.inputs, batch.conditioning, step)
    return terms


def diagnosed_episodes(config: dict[str, Any], num_steps: int) -> EpisodeSubset:
    """Returns windows over the held-out episodes, or over the training ones if none are held out."""

    episodes = all_episodes(config, num_steps, config["data"]["frameskip"], ["pixels", "action"])
    training_windows, held_out = split(config, episodes)
    return held_out if len(held_out.episodes) else training_windows


def held_out_frames(config: dict[str, Any], count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns count frames [count, 1, 3, H, W] of held-out episodes and the action [count, 1, A] taken at each.

    They are of training episodes, with a warning, if none are held out. Episodes with fewer give each of their frames
    once, with a warning.
    """

    frames = diagnosed_episodes(config, 1)
    if not config["data"]["test_fraction"]:
        logger.warning(
            "data.test_fraction is 0, so collapse is measured on training frames, as are the action signals."
        )
    steps = visualize.held_out_steps(frames, training.collapse_count(len(frames), count))
    return steps["pixels"], steps["action"]


def train(config: dict[str, Any]) -> LeWM:
    """Trains LeWM in a new run directory and saves a checkpoint after each epoch."""

    optimiser_config, logs_config = config["optimization"], config["logging"]

    device, settings, path = training.start(config)
    model, optimizer, loader = build(config, device)
    grad_clip, full = optimiser_config["grad_clip"], logs_config["diagnostics"] == "full"
    if logs_config["diagnostics_every"]:
        held_out = held_out_frames(config, collapse_frames(config))
        windows = None
        predictor = config["model"]["predictor"]
        if components.PREDICTORS[predictor].requires is None:
            logger.warning(
                f"model.predictor is {predictor!r}, which reads no actions, so the action signals are not logged."
            )
        else:
            episodes = functools.partial(diagnosed_episodes, config)
            windows = world.logged_windows(episodes, model.history_size + 1, ACTION_WINDOWS)

    total_steps = training.total_steps(config, loader)
    warmup_steps = training.warmup_steps(total_steps, optimiser_config["warmup_fraction"])

    logger.info(f"device {device}, {len(loader)} steps per epoch, {total_steps} steps, {warmup_steps} warmup steps")

    runtime.compile_modules(settings, *model.children())
    with contextlib.ExitStack() as hooks:
        media_every = logs_config["media_every"]
        if media_every:
            encoder_output, watching = online.watch_target_tokens(model.encoder)
            hooks.enter_context(watching)
            latents, watching = online.watch_target_tokens(model.projector)
            hooks.enter_context(watching)
        for epoch, step, batch in training.steps(
            config, path, loader, {"model": model, "optimizer": optimizer}, device
        ):
            learning_rate, weight_decay = training.set_cosine_schedule(
                optimizer, optimiser_config, step, total_steps, warmup_steps
            )

            signals: dict[str, float] | None = {} if training.diagnostics_due(logs_config, step, total_steps) else None
            loss, terms = training.optimize(
                model, optimizer, training_step, batch, step, device, settings, grad_clip, signals, full
            )

            if media_every and step % media_every == 0:
                pictures = to_pixels(batch.inputs.flatten(0, 1)[: visualize.SHOWN])
                patches = encoder_output["tokens"][:, -(cast(int, model.encoder.grid_size) ** 2) :]
                visualize.log_patch_features(path, step, pictures, patches)
                visualize.log_spectrum(path, step, latents["tokens"])

            if step % logs_config["log_every"] == 0:
                training.log_step(path, epoch, step, loss, learning_rate, terms)

            # after the images, because this forward pass overwrites what they are drawn from.
            if signals is not None:
                pooled: dict[str, torch.Tensor] | None = {} if full else None
                metrics = diagnostics.collapse_metrics(model, held_out, config["data"]["batch_size"], device, pooled)
                if windows is not None:
                    metrics |= world.action_metrics(model, windows, model.history_size + 1, device, full=full)
                training.log_diagnostics(path, epoch, step, {**metrics, **signals}, pooled=pooled)

    return model


def check(config: dict[str, Any]) -> None:
    """Raises ValueError, in one line, for views, a predictor, a target or a data.path that cannot work."""

    components.check_windows(config, conditioning(config))
    components.check_no_copy(config["loss"])
    data_path = config["data"]["path"]
    if config["data"]["fake_data"]:
        return
    if not pathlib.Path(data_path).exists():
        raise ValueError(f"data.path is {data_path!r}, which does not exist. Give a Lance episode dataset.")
    check_format(data_path)


def env(config: dict[str, Any]) -> str | None:
    """Returns the environment the file name of data.path names, e.g. pusht; None unless it names exactly one.

    None for data.fake_data too, whose episodes of noise come from no environment.
    """

    if config["data"].get("fake_data"):
        return None
    stem = pathlib.Path(config["data"]["path"]).stem
    named = [name for name in envs.ENVS if name in stem]
    return named[0] if len(named) == 1 else None


variants.register(
    "lewm",
    variants.Method(
        build,
        training_step,
        load_world_model=load_world_model,
        held_out_episodes=held_out_episodes,
        check=check,
        env=env,
        train=train,
        import_weights=import_weights,
        imported_weights_saw_held_out_episodes=True,  # the authors hold out windows, not episodes.
        errors=(ImportError, ValueError),
    ),
)

if __name__ == "__main__":
    training.main(__doc__)
