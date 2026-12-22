"""Planner interface with World Model i.e. latent frames, imagined futures and cost."""

from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch
from torch import Tensor

BATCH_SIZE = 64


@runtime_checkable
class WorldModel(Protocol):
    """A model that predicts what follows a sequence of actions, in its own latent space.

    B environments, S candidate action sequences, H actions per sequence, A action dimension. The trailing
    dimensions of a latent are the model's own, such as tokens and width [N, D].

    Attributes:
        action_block: How many environment actions one action of the model holds, side by side. A is the
            environment's action width times this.
    """

    action_block: int

    def encode(self, frames: Tensor) -> Tensor:
        """Encodes each frame on its own.

        Args:
            frames: [B, T, C, H, W].

        Returns:
            Latents [B, T, ...].
        """
        ...

    def rollout(self, latents: Tensor, actions: Tensor, state: Tensor | None = None) -> Tensor:
        """Imagines the latents that follow each candidate action sequence. Gradients flow to the actions.

        Args:
            latents: Latents of the frames seen so far, [B, T0, ...].
            actions: Candidate sequences, [B, S, H, A].
            state: What the model needs besides frames at each frame seen, such as proprioception, [B, T0, ...].

        Returns:
            The predicted latent after each action, [B, S, H, ...].
        """
        ...

    def cost(self, predicted: Tensor, goal: Tensor) -> Tensor:
        """Scores each imagined future against the goal; lower is closer.

        Args:
            predicted: [B, S, H, ...], from rollout.
            goal: The latent of each environment's goal frame, [B, ...].

        Returns:
            One cost per candidate sequence, [B, S].
        """
        ...


def channels_first(frames: Any) -> Tensor:
    """uint8 frames [..., H, W, C] -> [..., C, H, W]."""

    return torch.as_tensor(np.asarray(frames)).movedim(-1, -3)


@torch.no_grad()
def encode(model: WorldModel, frames: Any, device: torch.device) -> Tensor:
    """frames uint8 [N, T, H, W, C] -> latents [N, T, ...], a batch at a time."""

    return torch.cat([model.encode(batch.to(device)) for batch in channels_first(frames).split(BATCH_SIZE)])
