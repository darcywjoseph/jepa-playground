"""Train V-JEPA 2-AC as an action-conditioned predictor on top of a frozen V-JEPA 2 encoder.

Usage:
    jepa-playground train vjepa2/toy_VJEPA2_AC encoder_checkpoint=null optimization.epochs=5

as per official implementation, the encoder is frozen and the predictor is trained.
"""

import functools
import logging
import pathlib
from collections.abc import Sized
from typing import Any, cast

import torch
from torchvision.utils import make_grid

from jepa_playground import components, encoder, losses, run, runtime, targets, training, variants, views, world_model
from jepa_playground.data import normalised, to_pixels
from jepa_playground.data.episodes import Episodes
from jepa_playground.envs import toy_world
from jepa_playground.eval import diagnostics, visualize, world
from jepa_playground.variants.vjepa2.model_ac import (
    VJEPA2AC,
    ac_loss,
    check_rollout_steps,
    frame_tokens,
    predict_frames,
)
from jepa_playground.views import Batch

logger = logging.getLogger(__name__)

HELD_OUT_SEED = 1
ACTION_WINDOWS = 12  # held-out windows the action signals are measured on; 64 would cost over two training steps
# the columns of a window the predictor is given and their widths. In the toy world each is an x and a y.
CONDITIONING = {"action": 2, "state": 2}
ENCODER_KEYS = ("encoder", "image_size", "patch_size", "tubelet_size", "embedding_dimension", "depth", "num_heads")


def load_frozen_encoder(checkpoint: str | None, model_config: dict[str, Any]) -> encoder.VisionTransformer:
    """Builds the encoder model.encoder names, loads a V-JEPA 2 checkpoint's weights into it and freezes it."""

    tubelet_size = model_config["tubelet_size"]
    vit = components.build_encoder(model_config, num_frames=tubelet_size, tubelet_size=tubelet_size)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu")["model"]
        # a run without an EMA copy has no target encoder. Its encoder made the targets.
        prefix = "target_encoder." if any(k.startswith("target_encoder.") for k in state) else "context_encoder."
        vit.load_state_dict({k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)})
    return vit.requires_grad_(False).eval()


def build_views(config: dict[str, Any]) -> views.CheckedViews:
    """Returns the view maker views.type names, for windows of toy episodes."""

    model_config = config["model"]
    grid_size = model_config["image_size"] // model_config["patch_size"]
    return components.build_views(config["views"], grid_size, conditioning=CONDITIONING)


def training_episodes(config: dict[str, Any], num_frames: int) -> toy_world.Trajectories:
    """Returns the episodes the run draws, each a window of num_frames frames."""

    seed = config["run"]["seed"]
    return toy_world.Trajectories(config["data"]["num_episodes"], num_frames, seed + (seed >= HELD_OUT_SEED))


def build_model(config: dict[str, Any]) -> VJEPA2AC:
    """Builds the frozen encoder and the predictor as one model, from the parts the config names."""

    model_config, loss_config = config["model"], config["loss"]
    vit = load_frozen_encoder(config["encoder_checkpoint"], model_config)
    predictor = components.build_predictor(
        model_config, vit, action_dimension=CONDITIONING["action"], state_dimension=CONDITIONING["state"]
    )
    prediction_loss = components.lookup(components.PREDICTION_LOSSES, loss_config["prediction"], "loss.prediction")
    return VJEPA2AC(vit, predictor, toy_world.step, loss_config["rollout_steps"], prediction_loss)


def build(
    config: dict[str, Any], device: torch.device, phase: str | None = None
) -> tuple[VJEPA2AC, torch.optim.Optimizer, torch.utils.data.DataLoader]:
    """Builds the model, the predictor's optimiser and the loader of toy windows.

    Args:
        config: config dict loaded from a yaml file.
        device: where the model lives.
        phase: unused; V-JEPA 2-AC trains in one phase.

    Returns:
        (model, optimizer, loader). The optimiser's param groups have no learning rate or weight
        decay set yet; the training loop sets both every step. The loader yields a `views.Batch` of windows
        [B, T, 3, H, W], whose conditioning is the action and then the state of each frame but the last, [B, T - 1, 4].
    """

    model = build_model(config).to(device)
    view_maker = build_views(config)
    windows = view_maker.wrap(training_episodes(config, view_maker.num_frames))
    loader = training.train_loader(windows, config["data"], view_maker)
    return model, training.build_optimizer(device, model.predictor), loader


def load_world_model(config: dict[str, Any], checkpoint: dict[str, Any], device: torch.device) -> VJEPA2AC:
    """Returns the frozen model a checkpoint of this variant holds, ready to plan with."""

    # the checkpoint carries the encoder, so the V-JEPA 2 run it came from is not read again.
    model = build_model({**config, "encoder_checkpoint": None}).to(device)
    model.encoder.load_state_dict(checkpoint["encoder"])
    model.predictor.load_state_dict(checkpoint["predictor"])
    return model.requires_grad_(False).eval()


def held_out_episodes(config: dict[str, Any], num_steps: int, frameskip: int = 1) -> Episodes:
    """Returns windows over toy episodes that training never drew."""

    data_config = config["data"]
    episodes = toy_world.episodes(data_config["held_out_episodes"], data_config["held_out_frames"], HELD_OUT_SEED)
    return Episodes.from_episodes(episodes, num_steps, frameskip)


def diagnosed_episodes(config: dict[str, Any], dataset: toy_world.Trajectories, count: int, num_steps: int) -> Episodes:
    """Returns windows over the held-out episodes, or over at most count of the training ones if none are held out."""

    if config["data"]["held_out_episodes"]:
        return held_out_episodes(config, num_steps)
    episodes = toy_world.episodes(min(len(dataset), count), dataset.num_frames, dataset.seed)
    return Episodes.from_episodes(episodes, num_steps)


def held_out_frames(
    config: dict[str, Any], dataset: toy_world.Trajectories, count: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns count frames [count, 1, 3, H, W] of held-out episodes, the action taken at each and its state.

    They are of training episodes, with a warning, if none are held out. Episodes with fewer give each of their frames
    once, with a warning. The last frame of an episode has no action and gets that of standing still.

    Args:
        dataset: the training episodes.
    """

    frames = diagnosed_episodes(config, dataset, count, 1)
    if not config["data"]["held_out_episodes"]:
        logger.warning(
            "data.held_out_episodes is 0, so collapse is measured on training frames, as are the action signals."
        )
    steps = visualize.held_out_steps(frames, training.collapse_count(len(frames), count))
    return steps["pixels"], steps["action"].nan_to_num(0.0), steps["state"]


def actions_and_states(batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the action taken at each frame of the windows but the last and the state there, both [B, T - 1, 2]."""

    assert batch.conditioning is not None
    actions, states = batch.conditioning.split(list(CONDITIONING.values()), dim=-1)
    return actions, states


def training_step(model: VJEPA2AC, batch: Batch, step: int) -> dict[str, torch.Tensor]:
    """Returns the loss to backpropagate and its two terms for one batch already on the model's device.

    Args:
        step: the optimiser step; unused.

    Returns:
        {"loss": teacher_loss + rollout_loss, "teacher_loss", "rollout_loss"}.
    """

    actions, states = actions_and_states(batch)
    tokens = frame_tokens(model.encoder, normalised(batch.inputs))
    z = targets.layer_norm(tokens)
    teacher_loss, rollout_loss = model.latent_losses(z, actions, states)

    target = z.float()

    def prediction_loss(prediction: torch.Tensor) -> torch.Tensor:
        def predictor(seen: torch.Tensor, *_: torch.Tensor) -> torch.Tensor:
            return prediction[:, : seen.size(1)]

        teacher, rollout = ac_loss(predictor, target, actions, states, model.rollout_steps, model.prediction_loss)
        return teacher + rollout

    model.comparison = losses.Comparison(tokens[:, 1:].float(), target[:, 1:], prediction_loss)
    return {"loss": teacher_loss + rollout_loss, "teacher_loss": teacher_loss, "rollout_loss": rollout_loss}


@torch.no_grad()
def log_media(path: pathlib.Path, step: int, model: VJEPA2AC, batch: Batch) -> None:
    """Logs for the viewer how far each patch of the next frame was from its teacher-forced prediction.

    The first two windows of the batch are run again. Their frames after the first are drawn one window per row,
    and under them the same frames coloured by error, since every patch is predicted and the colour hides the frame.
    """

    shown = 2
    frames, (actions, states) = batch.inputs, actions_and_states(batch)
    z = model.encode(frames[:shown])
    prediction = predict_frames(model.predictor, z[:, :-1], actions[:shown], states[:shown])
    error = (prediction - z[:, 1:]).abs().mean(dim=-1).flatten(0, 1).float().cpu()
    pictures = to_pixels(frames[:shown, 1:].flatten(0, 1)).cpu()
    steps = frames.size(1) - 1
    image = torch.cat([make_grid(pictures, nrow=steps), visualize.error_overlay(pictures, error, nrow=steps)], dim=1)
    run.log_image(path, "prediction_error", step, image)


def train(config: dict[str, Any]) -> torch.nn.Module:
    """Train the predictor in a new run directory and save it after each epoch."""

    data_config, optimiser_config, logs_config = config["data"], config["optimization"], config["logging"]

    resolve(config)  # the train command has done this already; a call from Python has not.
    device, settings, path = training.start(config)
    model, optimizer, loader = build(config, device)
    vit, predictor = model.encoder, model.predictor
    dataset = training_episodes(config, build_views(config).num_frames)
    full = logs_config["diagnostics"] == "full"
    if logs_config["diagnostics_every"]:
        held_out = held_out_frames(config, dataset, 2 * config["model"]["embedding_dimension"])
        episodes = functools.partial(diagnosed_episodes, config, dataset, ACTION_WINDOWS)
        windows = world.logged_windows(episodes, dataset.num_frames, ACTION_WINDOWS)

    total_steps = training.total_steps(config, loader)
    warmup_steps = training.warmup_steps(total_steps, optimiser_config["warmup_fraction"])
    decay_steps = round(total_steps * optimiser_config["decay_fraction"])

    logger.info(f"device {device}, {len(cast(Sized, loader.dataset))} episodes, {total_steps} steps")

    runtime.compile_modules(settings, vit, predictor)
    parts: dict[str, training.Stateful] = {"predictor": predictor, "encoder": vit, "optimizer": optimizer}
    encoded: list[torch.Tensor] = []
    clips: torch.Tensor | None = None
    for epoch, step, batch in training.steps(config, path, loader, parts, device):
        learning_rate = training.warmup_hold_decay_schedule(
            step,
            total_steps,
            warmup_steps,
            decay_steps,
            optimiser_config["start_lr"],
            optimiser_config["lr"],
            optimiser_config["final_lr"],
        )
        training.set_lr_and_weight_decay(optimizer, learning_rate, optimiser_config["weight_decay"])

        signals: dict[str, float] | None = {} if training.diagnostics_due(logs_config, step, total_steps) else None
        loss, terms = training.optimize(
            model, optimizer, training_step, batch, step, device, settings, signals=signals, full=full
        )

        if step % logs_config["log_every"] == 0:
            training.log_step(path, epoch, step, loss, learning_rate, terms)
        if signals is not None:
            if not encoded:  # inside the loop, which has loaded the encoder of a resumed run
                frames, *taken = held_out
                batches = frames.split(data_config["batch_size"])
                encoded = [torch.cat([model.encode(batch.to(device)).cpu() for batch in batches]), *taken]
                if windows is not None:
                    clips = world_model.encode(model, windows["pixels"], device)
            pooled: dict[str, torch.Tensor] | None = {} if full else None
            metrics = diagnostics.collapse_metrics(model, encoded, data_config["batch_size"], device, pooled)
            if windows is not None:
                metrics |= world.action_metrics(model, windows, dataset.num_frames, device, clips, full)
            training.log_diagnostics(path, epoch, step, {**metrics, **signals}, pooled=pooled)
        if logs_config["media_every"] and step % logs_config["media_every"] == 0:
            with runtime.autocast(device, settings):
                log_media(path, step, model, batch)

    return predictor


def resolve(config: dict[str, Any]) -> None:
    """Sets, in place, the encoder's settings in model to those of the run that saved encoder_checkpoint.

    Raises:
        ValueError: if encoder_checkpoint is neither a file nor null.
    """

    checkpoint, model_config = config["encoder_checkpoint"], config["model"]
    if checkpoint is None:
        return
    if not pathlib.Path(checkpoint).is_file():
        raise ValueError(
            f"encoder_checkpoint is {checkpoint!r}, which is not a file. Train V-JEPA 2 first, or set "
            "encoder_checkpoint=null for a random frozen encoder."
        )
    saved = torch.load(checkpoint, map_location="cpu", mmap=True).get("config", {}).get("model", {})
    for key in ENCODER_KEYS:
        if key in saved and saved[key] != model_config[key]:
            logger.info(f"model.{key} is {saved[key]}, as in {checkpoint}, not the config's {model_config[key]}")
            model_config[key] = saved[key]


def check(config: dict[str, Any]) -> None:
    """Raises ValueError, in one line, for views, a predictor, a rollout or shares of the run that cannot work."""

    components.check_windows(config, CONDITIONING, functools.partial(training_episodes, config))
    if config["model"]["predictor"] == "none":
        raise ValueError("model.predictor is 'none', but the predictor is all that V-JEPA 2-AC trains.")
    check_rollout_steps(config["loss"]["rollout_steps"], build_views(config).num_frames)
    warmup, decay = (config["optimization"][key] for key in ("warmup_fraction", "decay_fraction"))
    if min(warmup, decay) < 0 or warmup + decay > 1:
        raise ValueError(
            f"optimization.warmup_fraction is {warmup} and optimization.decay_fraction is {decay}, but they are "
            "shares of one run: set each from 0 and both to at most 1 together."
        )


variants.register(
    "vjepa2_ac",
    variants.Method(
        build,
        training_step,
        load_world_model=load_world_model,
        held_out_episodes=held_out_episodes,
        resolve=resolve,
        check=check,
        env=lambda config: "toy",
        train=train,
    ),
)

if __name__ == "__main__":
    training.main(__doc__)
