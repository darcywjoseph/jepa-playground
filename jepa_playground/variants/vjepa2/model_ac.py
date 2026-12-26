"""V-JEPA 2-AC.

action-conditioned predictor that uses the frozen V-JEPA 2 encoder to create a world model.

Given embeddings of frames 0, ..., t , the robots state at each of them and the actions taken,
predict the embedding of frame t+1.
"""

from collections.abc import Callable

import torch
from torch import nn

from jepa_playground import encoder, losses, targets
from jepa_playground.data import normalised


@torch.no_grad()
def frame_tokens(vit: encoder.VisionTransformer, frames: torch.Tensor) -> torch.Tensor:
    """frames [B, T, 3, H, W] -> the encoder's tokens [B, T, N, D], each frame encoded on its own."""

    batch, steps = frames.shape[:2]
    inputs = frames.flatten(0, 1)
    if len(vit.input_size) == 3:
        inputs = inputs.unsqueeze(2).repeat(1, 1, vit.input_size[0], 1, 1)
    tokens: torch.Tensor = vit(inputs)
    return tokens.unflatten(0, (batch, steps))


def predict_frames(
    predictor: Callable[..., torch.Tensor], tokens: torch.Tensor, actions: torch.Tensor, states: torch.Tensor
) -> torch.Tensor:
    """Returns the predicted embeddings of the frame after each one given, [B, T, N, D], layer-normed as targets are.

    Args:
        predictor: takes (context, positions, conditioning), as the parts in jepa_playground.predictor do.
        tokens: layer-normed embeddings of the frames, [B, T, N, D].
        actions: the action taken at each frame, [B, T, A].
        states: the state at each frame, [B, T, S].
    """

    return targets.layer_norm(predictor(tokens, None, torch.cat([actions, states], dim=-1)))


def check_rollout_steps(rollout_steps: int, num_frames: int) -> None:
    """Raises ValueError unless a window of num_frames frames holds a rollout of rollout_steps predictions."""

    if not 1 <= rollout_steps <= num_frames - 1:
        raise ValueError(
            f"loss.rollout_steps is {rollout_steps}, but a window of {num_frames} frames has {num_frames - 1} to "
            f"predict; use 1 to {num_frames - 1}."
        )


def ac_loss(
    predictor: Callable[..., torch.Tensor],
    z: torch.Tensor,
    actions: torch.Tensor,
    states: torch.Tensor,
    rollout_steps: int,
    prediction_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = losses.l1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher-forcing and rollout losses.

    Args:
        predictor: as `predict_frames` takes it.
        z: true frame embeddings [B, T, N, D].
        actions: [B, T - 1, A]; action t moves frame t to t + 1.
        states: the state at each frame but the last, [B, T - 1, S]; any after it are not read.
        rollout_steps: how many predictions the rollout makes, each fed back in for the next.
        prediction_loss: scalar loss between predicted and true embeddings; see jepa_playground.losses.

    Returns:
        (teacher_forcing_loss, rollout_loss).
    """

    def predict(frames: torch.Tensor, steps: int) -> torch.Tensor:
        return predict_frames(predictor, frames, actions[:, :steps], states[:, :steps])

    check_rollout_steps(rollout_steps, z.size(1))

    # teacher forcing: true frames 0..T-2 in, guesses for frames 1..T-1 out, all in one pass.
    steps = z.size(1) - 1
    teacher = predict(z[:, :-1], steps)
    teacher_loss = prediction_loss(teacher, z[:, 1:])

    # rollout: start from the true frame 0 and the teacher-forced guess for frame 1, then feed guesses back.
    rolled = torch.cat([z[:, :1], teacher[:, :1]], dim=1)  # [B, 2, N, D]
    for n in range(1, rollout_steps):
        next_frame = predict(rolled, n + 1)[:, -1:]  # guess for frame n + 1
        rolled = torch.cat([rolled, next_frame], dim=1)
    rollout_loss = prediction_loss(rolled[:, 1:], z[:, 1 : rollout_steps + 1])

    return teacher_loss, rollout_loss


class VJEPA2AC(nn.Module):
    """V-JEPA 2-AC: a frozen V-JEPA 2 encoder and the action-conditioned predictor trained on its embeddings."""

    action_block = 1
    comparison: losses.Comparison

    def __init__(
        self,
        vit: encoder.VisionTransformer,
        predictor: nn.Module,
        state_step: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        rollout_steps: int,
        prediction_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = losses.l1,
    ) -> None:
        super().__init__()
        self.encoder = vit
        self.predictor = predictor
        self.state_step = state_step  # (states [..., S], actions [..., A]) -> the states the actions lead to
        self.rollout_steps = rollout_steps  # how many predictions the rollout of the loss makes
        self.prediction_loss = prediction_loss

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """frames [B, T, 3, H, W], uint8 or normalised -> the frozen encoder's layer-normed tokens [B, T, N, D]."""

        return targets.layer_norm(frame_tokens(self.encoder, normalised(frames)))

    def latent_loss(self, tokens: torch.Tensor, actions: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """The training loss of windows whose frames are encoded already.

        Args:
            tokens: [B, T, N, D], what `encode` gives.
            actions: the action taken at each frame but the last, [B, T - 1, A].
            states: the state at each frame but the last, [B, T - 1, S]; any after it are not read.
        """

        teacher_loss, rollout_loss = ac_loss(
            self.predictor, tokens, actions, states, self.rollout_steps, self.prediction_loss
        )
        return teacher_loss + rollout_loss

    def forward(self, frames: torch.Tensor, actions: torch.Tensor, states: torch.Tensor) -> dict[str, torch.Tensor]:
        """Computes the loss for a batch of windows.

        Args:
            frames: [B, T, 3, H, W], uint8 or already normalised.
            actions: the action taken at each frame but the last, [B, T - 1, A].
            states: the state at each frame but the last, [B, T - 1, S].

        Returns:
            {"loss": scalar to backpropagate, the sum of the other two, "teacher_loss", "rollout_loss"}.
        """

        tokens = frame_tokens(self.encoder, normalised(frames))
        z = targets.layer_norm(tokens)
        self.keep_comparison(tokens, z, actions, states)
        teacher_loss, rollout_loss = ac_loss(
            self.predictor, z, actions, states, self.rollout_steps, self.prediction_loss
        )
        return {"loss": teacher_loss + rollout_loss, "teacher_loss": teacher_loss, "rollout_loss": rollout_loss}

    def keep_comparison(
        self, tokens: torch.Tensor, z: torch.Tensor, actions: torch.Tensor, states: torch.Tensor
    ) -> None:
        """Keeps a step's tokens [B, T, N, D], whose frames after the first are the targets, for the diagnostics."""

        z = z.float()

        def prediction_loss(prediction: torch.Tensor) -> torch.Tensor:
            def predictor(seen: torch.Tensor, *_: torch.Tensor) -> torch.Tensor:
                return prediction[:, : seen.size(1)]

            teacher, rollout = ac_loss(predictor, z, actions, states, self.rollout_steps, self.prediction_loss)
            return teacher + rollout

        self.comparison = losses.Comparison(tokens[:, 1:].float(), z[:, 1:], prediction_loss)

    def representations(
        self, tokens: torch.Tensor, actions: torch.Tensor, states: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Returns the tokens `diagnostics.collapse_metrics` measures, the predictions normalised as the loss sees them.

        Args:
            tokens: [B, T, N, D], what `encode` gives. The encoder is frozen, so a run encodes its frames only once.
            actions: [B, T, A].
            states: [B, T, S].
        """

        return {"": tokens, "prediction_": predict_frames(self.predictor, tokens, actions, states)}

    def trained_parts(self) -> dict[str, nn.Module]:
        """Returns the modules that gradients train, by the name their gradient norm is logged under."""

        return {"predictor": self.predictor}

    def rollout(self, latents: torch.Tensor, actions: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
        """Imagines the frames that follow each action sequence, feeding every prediction back in.

        Only the last frame seen is used: the actions that led to it are not given, and the predictor needs them.

        Args:
            latents: tokens of the frames seen so far, [B, T0, N, D].
            actions: candidate sequences, [B, S, H, A].
            state: the state at each frame seen, [B, T0, ...].

        Returns:
            The predicted tokens after each action, [B, S, H, N, D].
        """

        if state is None:
            raise ValueError("V-JEPA 2-AC predicts from the state at the current frame; pass state [B, T0, ...].")
        samples, horizon = actions.shape[1:3]
        plans = actions.flatten(0, 1)  # [B * S, H, A]
        frames = latents[:, None, -1:].expand(-1, samples, -1, -1, -1).flatten(0, 1)  # [B * S, 1, N, D]
        states = state[:, None, -1:].expand(-1, samples, -1, -1).flatten(0, 1)  # [B * S, 1, ...]
        for h in range(horizon):
            prediction = predict_frames(self.predictor, frames, plans[:, : h + 1], states)[:, -1:]
            frames = torch.cat([frames, prediction], dim=1)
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
