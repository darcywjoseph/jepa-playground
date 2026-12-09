"""V-JEPA 2-AC.

action-conditioned predictor that uses the frozen V-JEPA 2 encoder to create a world model.

Given embeddings of frames 0, ..., t , the robots state at each of them and the actions taken,
predict the embedding of frame t+1.
"""

import torch
from torch import nn

from jepa_playground import encoder


class ACPredictor(nn.Module):
    """Action-conditioned predictor i.e. predict embeddings from previous frame, actions and states."""

    def __init__(
        self,
        grid_size: int,
        embedding_dimension: int = 192,
        predictor_dimension: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        action_dimension: int = 2,
    ) -> None:
        super().__init__()

        self.tokens_per_frame = grid_size * grid_size
        self.input_projection = nn.Linear(embedding_dimension, predictor_dimension)
        self.action_encoder = nn.Linear(action_dimension, predictor_dimension)
        self.state_encoder = nn.Linear(action_dimension, predictor_dimension)

        self.blocks = nn.ModuleList(
            [encoder.Block(predictor_dimension, num_heads, rope_grid_size=grid_size) for _ in range(depth)]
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
