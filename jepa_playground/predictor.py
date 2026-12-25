"""JEPA predictor. Predict target embeddings from context embeddings."""

import torch
from torch import nn

from jepa_playground import encoder


class Predictor(nn.Module):
    """A transformer that predicts embeddings at masked positions.

    Input is the encoders output for for the context patches.
    For every target position, a token representing a masked patch plus its position is provided: a sin-cos
    embedding added to it, or with RoPE a rotation inside attention.
    i.e. Ask "what is at position p?

    Can be used for I-JEPA (num_time_steps == 1) and V-JEPA (num_time_steps > 1).
    """

    position_embedding: torch.Tensor

    def __init__(
        self,
        grid_size: int,
        embedding_dimension: int = 192,
        predictor_dimension: int = 96,
        depth: int = 4,
        num_heads: int = 3,
        num_time_steps: int = 1,
        use_rope: bool = False,
        num_mask_tokens: int = 1,
        zero_init_mask_tokens: bool = False,
    ) -> None:
        """
        Args:
            num_time_steps: tubelets along time, which sizes the sin-cos position table. RoPE reads positions from
                the token indices and ignores it.
            num_mask_tokens: learned mask tokens, one per mask type; forward's mask_index picks one. I-JEPA has one,
                V-JEPA one per mask type.
            zero_init_mask_tokens: start the mask tokens at zero, as V-JEPA does, rather than at std 0.02 as I-JEPA.
        """

        super().__init__()

        self.use_rope = use_rope
        self.input_projection = nn.Linear(embedding_dimension, predictor_dimension)
        self.mask_token = nn.Parameter(torch.zeros(num_mask_tokens, 1, predictor_dimension))

        if not use_rope:
            position_embedding = encoder.get_pos_embed(predictor_dimension, grid_size, num_time_steps)
            self.register_buffer("position_embedding", position_embedding.unsqueeze(0))  # [1, N, P]

        rope_grid_size = grid_size if use_rope else None
        self.blocks = nn.ModuleList(
            [
                encoder.Block(
                    predictor_dimension, num_heads, rope_grid_size=rope_grid_size, heads_key="predictor_num_heads"
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(predictor_dimension)
        self.output_projection = nn.Linear(predictor_dimension, embedding_dimension)

        self.apply(encoder.init_weights)
        if not zero_init_mask_tokens:
            nn.init.trunc_normal_(self.mask_token, std=0.02)
        encoder.rescale_blocks(self.blocks)

    def forward(
        self,
        context_tokens: torch.Tensor,
        context_idx: torch.Tensor,
        target_idx: torch.Tensor,
        mask_index: int = 0,
    ) -> torch.Tensor:
        """
        Predict embeddings for a single target block.

        Args:
            context_tokens: encoder embedding of the context
            context_idx: patch index of context tokens
            target_idx: patch indeces to predict
            mask_index: which mask type the targets come from, so which mask token stands in for them.

        Returns:
            predicted embeddings at the target positions.
        """

        batch = context_tokens.size(0)
        num_targets = target_idx.size(1)

        x = self.input_projection(context_tokens)
        # as in the official code, mask types past the last token reuse tokens from the start.
        queries = self.mask_token[mask_index % len(self.mask_token)].expand(batch, num_targets, -1)

        if not self.use_rope:
            # encoders adds positions but in encoder-space but we need it in predictor-space
            position_embedding = self.position_embedding.expand(batch, -1, -1)
            x = x + encoder.gather_tokens(position_embedding, context_idx)
            queries = queries + encoder.gather_tokens(position_embedding, target_idx)

        # with RoPE the mask tokens are all identical; attention tells them apart by their rotation.
        x = torch.cat([x, queries], dim=1)
        token_idx = torch.cat([context_idx, target_idx], dim=1)

        for block in self.blocks:
            x = block(x, token_idx)
        x = self.norm(x)

        # filter to outputs at query positions (predictions). Removing context outputs.
        x = x[:, -num_targets:]
        return self.output_projection(x)
