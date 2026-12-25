"""V-JEPA 2-AC.

action-conditioned predictor that uses the frozen V-JEPA 2 encoder to create a world model.

Given embeddings of frames 0, ..., t , the robots state at each of them and the actions taken,
predict the embedding of frame t+1.
"""

from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F

from jepa_playground import encoder, losses, targets
from jepa_playground.data import normalised


class ACPredictor(nn.Module):
    """Action-conditioned predictor i.e. predict embeddings from previous frame, actions and states."""

    def __init__(
        self,
        grid_size: int,
        embedding_dimension: int = 192,
        predictor_dimension: int = 192,
        depth: int = 6,
        num_heads: int = 3,
    ) -> None:
        super().__init__()

        self.tokens_per_frame = grid_size * grid_size
        self.input_projection = nn.Linear(embedding_dimension, predictor_dimension)
        self.action_encoder = nn.Linear(2, predictor_dimension)
        self.state_encoder = nn.Linear(2, predictor_dimension)

        self.blocks = nn.ModuleList(
            [
                encoder.Block(predictor_dimension, num_heads, rope_grid_size=grid_size, heads_key="predictor_num_heads")
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(predictor_dimension)
        self.output_projection = nn.Linear(predictor_dimension, embedding_dimension)

        self.apply(encoder.init_weights)
        encoder.rescale_blocks(self.blocks)

    def forward(self, frames: torch.Tensor, actions: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """Predict the next frame's embedding after every step.

        Args:
            frames: frame embeddings, shape [B, T, N, D].
            actions: action taken after each frame, shape [B, T, A].
            states: state at each frame, shape [B, T, A].

        Returns:
            Predictions of shape [B, T, N, D]; entry t is the guess for frame t + 1.
        """

        batch, steps, tokens, _ = frames.shape
        if tokens != self.tokens_per_frame:
            raise ValueError(
                f"each frame has {tokens} tokens, but the predictor was built for {self.tokens_per_frame}: the "
                "positions of its attention are those of that grid."
            )
        group = tokens + 2  # action + state + frame tokens for each step

        x = self.input_projection(frames)  # [B, T, N, P]
        a = self.action_encoder(actions).unsqueeze(2)  # [B, T, 1, P]
        s = self.state_encoder(states).unsqueeze(2)
        x = torch.cat([a, s, x], dim=2).flatten(1, 2)  # [B, T * group, P]

        device = frames.device
        step = torch.arange(steps, device=device).repeat_interleave(group)  # [T * group]
        within = torch.cat([torch.zeros(2, device=device, dtype=torch.long), torch.arange(tokens, device=device)])
        token_idx = (step * tokens + within.repeat(steps)).expand(batch, -1)

        # block-causal i.e. a token may attend another if the other's step is not after its own
        attn_mask = step[:, None] >= step[None, :]  # [T * group, T * group]

        for block in self.blocks:
            x = block(x, token_idx, attn_mask)

        x = x.view(batch, steps, group, -1)[:, :, 2:]  # drop action and state outputs: [B, T, N, P]
        return self.output_projection(self.norm(x))


@torch.no_grad()
def frame_tokens(vit: encoder.VisionTransformer, frames: torch.Tensor) -> torch.Tensor:
    """frames [B, T, 3, H, W] -> the encoder's tokens [B, T, N, D], each frame encoded on its own."""

    batch, steps = frames.shape[:2]
    inputs = frames.flatten(0, 1)
    if len(vit.input_size) == 3:
        inputs = inputs.unsqueeze(2).repeat(1, 1, vit.input_size[0], 1, 1)
    tokens: torch.Tensor = vit(inputs)
    return tokens.unflatten(0, (batch, steps))


def encode_frames(vit: encoder.VisionTransformer, frames: torch.Tensor) -> torch.Tensor:
    """frames [B, T, 3, H, W] -> layer-normed embeddings [B, T, N, D], each frame encoded on its own."""

    return targets.layer_norm(frame_tokens(vit, frames))


def check_auto_steps(auto_steps: int, num_frames: int) -> None:
    """Raises ValueError unless a clip of num_frames frames holds a rollout of auto_steps predictions."""

    if not 1 <= auto_steps <= num_frames - 1:
        raise ValueError(
            f"loss.auto_steps is {auto_steps}, but a clip of {num_frames} frames has {num_frames - 1} frames to "
            f"predict; use 1 to {num_frames - 1}."
        )


def ac_loss(
    predictor: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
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

    action_block = 1
    comparison: losses.Comparison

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

        return encode_frames(self.encoder, normalised(frames))

    def latent_loss(self, tokens: torch.Tensor, actions: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """The training loss of clips whose frames are encoded already.

        Args:
            tokens: [B, T, N, D], what `encode` gives.
            actions: the action taken at each step but the last, [B, T - 1, A].
            states: [B, T, A].
        """

        teacher_loss, rollout_loss = ac_loss(
            self.predictor, tokens, actions, states, self.auto_steps, self.prediction_loss
        )
        return teacher_loss + rollout_loss

    def representations(
        self, tokens: torch.Tensor, actions: torch.Tensor, states: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Returns the tokens `diagnostics.collapse_metrics` measures, the predictions normalised as the loss sees them.

        Args:
            tokens: [B, T, N, D], what `encode` gives. The encoder is frozen, so a run encodes its frames only once.
            actions: [B, T, A].
            states: [B, T, A].
        """

        return {"": tokens, "prediction_": targets.layer_norm(self.predictor(tokens, actions, states))}

    def trained_parts(self) -> dict[str, nn.Module]:
        """Returns the modules that gradients train, by the name their gradient norm is logged under."""

        return {"predictor": self.predictor}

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
