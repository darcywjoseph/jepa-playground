"""Train V-JEPA 2-AC as an action-conditioned predictor on top of a frozen V-JEPA 2 encoder.

Usage:
    python -m jepa_playground.variants.vjepa2.train_ac <config.yaml> encoder_checkpoint=null optimization.epochs=5

as per official implementation, the encoder is frozen and the predictor is trained.
"""

import argparse
import logging
import pathlib
from collections.abc import Callable, Sequence, Sized
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.utils import make_grid

from jepa_playground import components, configure_logging, encoder, losses, run, runtime
from jepa_playground.config import load_config
from jepa_playground.data import IMAGENET_MEAN, IMAGENET_STD, to_pixels
from jepa_playground.data.episodes import Episodes
from jepa_playground.envs import toy_env
from jepa_playground.eval import visualize
from jepa_playground.utils import training_utils
from jepa_playground.variants.vjepa2.ac_predictor import ACPredictor

logger = logging.getLogger(__name__)

HELD_OUT_SEED = 1  # draws the toy episodes the evaluation starts from; training never draws with it


def load_frozen_encoder(checkpoint: str | None, model_config: dict[str, Any]) -> encoder.VisionTransformer:
    """Builds the encoder model.encoder names, loads a V-JEPA 2 checkpoint's weights into it and freezes it."""

    vit = components.lookup(components.ENCODERS, model_config["encoder"], "model.encoder")(
        image_size=model_config["image_size"],
        patch_size=model_config["patch_size"],
        embedding_dimension=model_config["embedding_dimension"],
        depth=model_config["depth"],
        num_heads=model_config["num_heads"],
        num_frames=model_config["tubelet_size"],
        tubelet_size=model_config["tubelet_size"],
    )
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu")["model"]
        # a run without an EMA copy has no target encoder. Its encoder made the targets.
        prefix = "target_encoder." if any(k.startswith("target_encoder.") for k in state) else "context_encoder."
        vit.load_state_dict({k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)})
    return vit.requires_grad_(False).eval()


@torch.no_grad()
def encode_frames(vit: encoder.VisionTransformer, frames: torch.Tensor) -> torch.Tensor:
    """frames [B, T, 3, H, W] -> layer-normed embeddings [B, T, N, D], each frame encoded on its own."""

    batch, steps = frames.shape[:2]
    inputs = frames.flatten(0, 1)  # [B*T, 3, H, W]
    if vit.tubelet_size is not None:
        # a video encoder reads whole tubelets, so each frame is repeated to fill one: [B*T, 3, tubelet, H, W]
        inputs = inputs.unsqueeze(2).repeat(1, 1, vit.tubelet_size, 1, 1)
    z = vit(inputs)  # [B*T, N, D]
    z = F.layer_norm(z, (z.size(-1),))
    return z.view(batch, steps, *z.shape[1:])


def check_auto_steps(auto_steps: int, num_frames: int) -> None:
    """Raises ValueError unless a clip of num_frames frames holds a rollout of auto_steps predictions."""

    if not 1 <= auto_steps <= num_frames - 1:
        raise ValueError(
            f"loss.auto_steps is {auto_steps}, but a clip of {num_frames} frames has {num_frames - 1} frames to "
            f"predict; use 1 to {num_frames - 1}."
        )


def ac_loss(
    predictor: ACPredictor,
    z: torch.Tensor,
    actions: torch.Tensor,
    states: torch.Tensor,
    auto_steps: int,
    prediction_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = losses.l1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher-forcing and rollout losses.

    Args:
        z: true frame embeddings [B, T, N, D].
        actions: [B, T - 1, A]; action t moves frame t to t + 1.
        states: [B, T, A].
        auto_steps: rollout length.
        prediction_loss: scalar loss between predicted and true embeddings; see jepa_playground.losses.

    Returns:
        (teacher_forcing_loss, rollout_loss).
    """

    def predict(frames: torch.Tensor, steps: int) -> torch.Tensor:
        prediction = predictor(frames, actions[:, :steps], states[:, :steps])
        return F.layer_norm(prediction, (prediction.size(-1),))  # same scale as the targets

    check_auto_steps(auto_steps, z.size(1))

    # teacher forcing: true frames 0..T-2 in, guesses for frames 1..T-1 out, all in one pass.
    steps = z.size(1) - 1
    teacher = predict(z[:, :-1], steps)
    teacher_loss = prediction_loss(teacher, z[:, 1:])

    # rollout: start from the true frame 0 and the teacher-forced guess for frame 1, then feed guesses back.
    rolled = torch.cat([z[:, :1], teacher[:, :1]], dim=1)  # [B, 2, N, D]
    for n in range(1, auto_steps):
        next_frame = predict(rolled, n + 1)[:, -1:]  # guess for frame n + 1
        rolled = torch.cat([rolled, next_frame], dim=1)
    rollout_loss = prediction_loss(rolled[:, 1:], z[:, 1 : auto_steps + 1])

    return teacher_loss, rollout_loss


class VJEPA2AC(nn.Module):
    """V-JEPA 2-AC: a frozen V-JEPA 2 encoder and the action-conditioned predictor trained on its embeddings."""

    action_block = 1  # one environment action per step

    def __init__(
        self,
        vit: encoder.VisionTransformer,
        predictor: ACPredictor,
        state_step: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        auto_steps: int,
        prediction_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = losses.l1,
    ) -> None:
        super().__init__()
        self.encoder = vit
        self.predictor = predictor
        self.state_step = state_step  # (states [..., A], actions [..., A]) -> the states the actions lead to
        self.auto_steps = auto_steps  # rollout length of the loss
        self.prediction_loss = prediction_loss

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """frames [B, T, 3, H, W], uint8 or already normalised -> the frozen encoder's tokens [B, T, N, D]."""

        if frames.dtype == torch.uint8:
            mean, std = (
                frames.new_tensor(values, dtype=torch.float32)[:, None, None]
                for values in (IMAGENET_MEAN, IMAGENET_STD)
            )
            frames = (frames / 255 - mean) / std
        return encode_frames(self.encoder, frames)

    def rollout(self, latents: torch.Tensor, actions: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
        """Imagines the frames that follow each action sequence, feeding every prediction back in.

        Only the last frame seen is used: the actions that led to it are not given, and the predictor needs them.

        Args:
            latents: tokens of the frames seen so far, [B, T0, N, D].
            actions: candidate sequences, [B, S, H, A].
            state: the state at each frame seen, [B, T0, A].

        Returns:
            The predicted tokens after each action, [B, S, H, N, D].
        """

        if state is None:
            raise ValueError("V-JEPA 2-AC predicts from the state at the current frame; pass state [B, T0, A].")
        samples, horizon = actions.shape[1:3]
        plans = actions.flatten(0, 1)  # [B * S, H, A]
        frames = latents[:, None, -1:].expand(-1, samples, -1, -1, -1).flatten(0, 1)  # [B * S, 1, N, D]
        states = state[:, None, -1:].expand(-1, samples, -1, -1).flatten(0, 1)  # [B * S, 1, A]
        for h in range(horizon):
            prediction = self.predictor(frames, plans[:, : h + 1], states)[:, -1:]
            frames = torch.cat([frames, F.layer_norm(prediction, (prediction.size(-1),))], dim=1)
            states = torch.cat([states, self.state_step(states[:, -1:], plans[:, h : h + 1])], dim=1)
        return frames[:, 1:].unflatten(0, (-1, samples))

    def cost(self, predicted: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """L1 distance between the last predicted frame and the goal frame.

        Args:
            predicted: [B, S, H, N, D], from rollout.
            goal: tokens of each goal frame, [B, N, D].

        Returns:
            [B, S], summed over the width and averaged over the tokens.
        """

        return (predicted[:, :, -1] - goal[:, None]).abs().sum(dim=-1).mean(dim=-1)


def build(
    config: dict[str, Any], device: torch.device, phase: str | None = None
) -> tuple[VJEPA2AC, torch.optim.Optimizer, torch.utils.data.DataLoader]:
    """Builds the frozen encoder and predictor as one model, the predictor's optimiser and the toy-episode loader.

    Args:
        config: config dict loaded from a yaml file.
        device: where the model lives.
        phase: unused; V-JEPA 2-AC trains in one phase.

    Returns:
        (model, optimizer, loader). The optimiser's param groups have no learning rate or weight
        decay set yet; the training loop sets both every step. The loader yields
        (frames [B, T, 3, H, W], states [B, T, 2], actions [B, T - 1, 2]).
    """

    data_config, model_config = config["data"], config["model"]

    vit = load_frozen_encoder(config["encoder_checkpoint"], model_config).to(device)
    predictor = ACPredictor(
        vit.grid_size,
        embedding_dimension=model_config["embedding_dimension"],
        predictor_dimension=model_config["predictor_dimension"],
        depth=model_config["predictor_depth"],
        num_heads=model_config["num_heads"],
    ).to(device)

    # the episodes follow run.seed but skip the held-out seed, so seed 0 draws the episodes it always has.
    seed = config["run"]["seed"]
    dataset = toy_env.Trajectories(
        data_config["num_episodes"], data_config["num_frames"], seed + (seed >= HELD_OUT_SEED)
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=data_config["batch_size"], shuffle=True, drop_last=True)

    optimizer = torch.optim.AdamW(training_utils.sort_parameter_groups(predictor), **runtime.adamw_options(device))

    loss_config = config["loss"]
    prediction_loss = components.lookup(components.PREDICTION_LOSSES, loss_config["prediction"], "loss.prediction")
    model = VJEPA2AC(vit, predictor, toy_env.step, loss_config["auto_steps"], prediction_loss)
    return model, optimizer, loader


def load_world_model(config: dict[str, Any], checkpoint: dict[str, Any], device: torch.device) -> VJEPA2AC:
    """Returns the frozen model a checkpoint of this variant holds, ready to plan with."""

    # the checkpoint carries the encoder, so the V-JEPA 2 run it came from is not read again.
    model = build({**config, "encoder_checkpoint": None}, device)[0]
    model.encoder.load_state_dict(checkpoint["encoder"])
    model.predictor.load_state_dict(checkpoint["predictor"])
    return model.requires_grad_(False).eval()


def held_out_episodes(config: dict[str, Any], num_steps: int, frameskip: int = 1) -> Episodes:
    """Returns windows over toy episodes that training never drew."""

    data_config = config["data"]
    episodes = toy_env.episodes(data_config["held_out_episodes"], data_config["held_out_frames"], HELD_OUT_SEED)
    return Episodes.from_episodes(episodes, num_steps, frameskip)


def training_step(model: VJEPA2AC, batch: Sequence[Any], step: int) -> dict[str, torch.Tensor]:
    """Returns the loss to backpropagate and its two terms for one batch already on the model's device.

    Args:
        batch: (frames [B, T, 3, H, W], states [B, T, 2], actions [B, T - 1, 2]).
        step: the optimiser step; unused.

    Returns:
        {"loss": teacher_loss + rollout_loss, "teacher_loss", "rollout_loss"}.
    """

    frames, states, actions = batch
    z = encode_frames(model.encoder, frames)
    teacher_loss, rollout_loss = ac_loss(model.predictor, z, actions, states, model.auto_steps, model.prediction_loss)
    return {"loss": teacher_loss + rollout_loss, "teacher_loss": teacher_loss, "rollout_loss": rollout_loss}


@torch.no_grad()
def log_media(
    path: pathlib.Path, step: int, model: VJEPA2AC, frames: torch.Tensor, states: torch.Tensor, actions: torch.Tensor
) -> None:
    """Logs for the viewer how far each patch of the next frame was from its teacher-forced prediction.

    The first two episodes of the batch are run again. Their frames after the first are drawn one episode per row,
    and under them the same frames coloured by error, since every patch is predicted and the colour hides the frame.

    Args:
        frames, states, actions: a batch as `training_step` takes it.
    """

    shown = 2
    z = encode_frames(model.encoder, frames[:shown])  # [S, T, N, D]
    prediction = model.predictor(z[:, :-1], actions[:shown], states[:shown, :-1])
    prediction = F.layer_norm(prediction, (prediction.size(-1),))
    error = (prediction - z[:, 1:]).abs().mean(dim=-1).flatten(0, 1).float().cpu()  # [S * (T - 1), N]
    pictures = to_pixels(frames[:shown, 1:].flatten(0, 1)).cpu()
    steps = frames.size(1) - 1
    image = torch.cat([make_grid(pictures, nrow=steps), visualize.error_overlay(pictures, error, nrow=steps)], dim=1)
    run.log_image(path, "prediction_error", step, image)


def train(config: dict[str, Any]) -> ACPredictor:
    """Train the predictor in a new run directory and save it after each epoch."""

    optimiser_config, logs_config = config["optimization"], config["logging"]

    device = training_utils.pick_device(config["runtime"]["device"])
    settings = runtime.setup(device, config["runtime"])
    path = run.start_run(config, device, settings)
    model, optimizer, loader = build(config, device)
    vit, predictor = model.encoder, model.predictor

    total_steps = optimiser_config["epochs"] * len(loader)
    if optimiser_config["max_steps"] is not None:
        total_steps = min(total_steps, optimiser_config["max_steps"])
    warmup_steps = round(total_steps * optimiser_config["warmup_fraction"])

    logger.info(f"device {device}, {len(cast(Sized, loader.dataset))} episodes, {total_steps} steps")

    state = run.load_checkpoint(path)
    if state is not None:
        predictor.load_state_dict(state["predictor"])
        vit.load_state_dict(state["encoder"])
        optimizer.load_state_dict(state["optimizer"])
    runtime.compile_modules(settings, vit, predictor)
    first_epoch, step = (0, 0) if state is None else (state["epoch"] + 1, state["step"])
    if step >= total_steps or first_epoch >= optimiser_config["epochs"]:
        logger.info("already finished, nothing to run")

    for epoch in range(first_epoch, optimiser_config["epochs"]):
        if step >= total_steps:
            break
        run.seed_epoch(config["run"]["seed"], epoch)
        for frames, states, actions in loader:
            if step >= total_steps:
                break

            learning_rate = training_utils.warmup_cosine_schedule(
                step,
                total_steps,
                warmup_steps,
                optimiser_config["start_lr"],
                optimiser_config["lr"],
                optimiser_config["final_lr"],
            )
            training_utils.set_lr_and_weight_decay(optimizer, learning_rate, optimiser_config["weight_decay"])

            frames, states, actions = frames.to(device), states.to(device), actions.to(device)
            with runtime.autocast(device, settings):
                terms = training_step(model, (frames, states, actions), step)
            loss, teacher_loss, rollout_loss = terms["loss"], terms["teacher_loss"], terms["rollout_loss"]

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % logs_config["log_every"] == 0:
                loss_value, teacher_value, rollout_value = loss.item(), teacher_loss.item(), rollout_loss.item()
                logger.info(
                    f"epoch {epoch} step {step} loss {loss_value:.2f} (teacher {teacher_value:.2f}, "
                    f"rollout {rollout_value:.2f}) lr {learning_rate:.2e}"
                )
                run.log(
                    path,
                    {
                        "step": step,
                        "epoch": epoch,
                        "loss": loss_value,
                        "lr": learning_rate,
                        "teacher_loss": teacher_value,
                        "rollout_loss": rollout_value,
                    },
                )
            if logs_config.get("media_every") and step % logs_config["media_every"] == 0:
                with runtime.autocast(device, settings):
                    log_media(path, step, model, frames, states, actions)
            step += 1

        # save the frozen encoder. planning must use the encoder the predictor was trained with.
        run.save_checkpoint(
            path,
            {
                "predictor": predictor.state_dict(),
                "encoder": vit.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "step": step,
                "config": config,
            },
        )

    return predictor


def main() -> None:
    """Reads the config and launches training."""

    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "config", help="Path to a YAML config, e.g. jepa_playground/variants/vjepa2/configs/toy_VJEPA2_AC.yaml"
    )
    parser.add_argument(
        "overrides", nargs="*", help="config values to replace, as section.key=value, e.g. optimization.lr=3e-4"
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config, args.overrides)
        components.check(config)
        check_auto_steps(config["loss"]["auto_steps"], config["data"]["num_frames"])
        runtime.check(config["runtime"])
        run.check_resume(config)
        checkpoint = config["encoder_checkpoint"]
        if checkpoint is not None and not pathlib.Path(checkpoint).is_file():
            raise ValueError(
                f"encoder_checkpoint is {checkpoint!r}, which is not a file. Train V-JEPA 2 first, or set "
                "encoder_checkpoint=null for a random frozen encoder."
            )
    except ValueError as error:
        parser.error(str(error))

    try:
        train(config)
    except FileExistsError as error:
        parser.error(str(error))
    print(f"saved {run.run_dir(config) / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
