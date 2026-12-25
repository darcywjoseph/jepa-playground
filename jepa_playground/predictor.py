"""JEPA predictors. Predict target embeddings from context embeddings, and from positions or a conditioning."""

from typing import Any, NamedTuple, Protocol

import torch
from torch import nn
from torch.nn import functional as F

from jepa_playground import encoder
from jepa_playground.projector import MLPProjector


class Positions(NamedTuple):
    """Where the context tokens sit and where to predict.

    Attributes:
        context_idx: patch indices of the context tokens, [B, K].
        target_idx: patch indices to predict, [B, M].
        mask_index: which mask type the targets come from, so which mask token stands in for them.
    """

    context_idx: torch.Tensor
    target_idx: torch.Tensor
    mask_index: int = 0


class Predictor(Protocol):
    """What every entry of `components.PREDICTORS` is: a module class that says what it reads besides the context.

    Attributes:
        requires: "positions", "conditioning" or None. Calling it without that is an error.
    """

    requires: str | None

    def __init__(self, *args: Any, **kwargs: Any) -> None: ...

    def forward(
        self, context: torch.Tensor, positions: Positions | None = None, conditioning: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Predicts target embeddings.

        Args:
            context: embeddings of the context tokens [B, K, P], of the frames [B, T, P] or of their tokens
                [B, T, N, P].
            positions: where the context tokens sit and where to predict.
            conditioning: [B, T, C], what is known and done at each frame: the action's columns, then the state's.
        """


class NoPredictor(nn.Module):
    """Gives the context back, so the prediction for a frame is the frame before it."""

    requires: str | None = None

    def forward(
        self, context: torch.Tensor, positions: Positions | None = None, conditioning: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Returns context."""

        return context


class TransformerPredictor(nn.Module):
    """A transformer that predicts embeddings at masked positions.

    Input is the encoders output for for the context patches.
    For every target position, a token representing a masked patch plus its position is provided: a sin-cos
    embedding added to it, or with RoPE a rotation inside attention.
    i.e. Ask "what is at position p?

    Can be used for I-JEPA (num_time_steps == 1) and V-JEPA (num_time_steps > 1).
    """

    requires: str | None = "positions"
    use_rope = False
    position_embedding: torch.Tensor

    def __init__(
        self,
        grid_size: int,
        embedding_dimension: int = 192,
        dimension: int = 96,
        depth: int = 4,
        num_heads: int = 3,
        num_time_steps: int = 1,
        num_mask_tokens: int = 1,
        zero_init_mask_tokens: bool = False,
    ) -> None:
        """
        Args:
            dimension: width of the blocks.
            num_time_steps: tubelets along time, which sizes the sin-cos position table. RoPE reads positions from
                the token indices and ignores it.
            num_mask_tokens: learned mask tokens, one per mask type; Positions.mask_index picks one. I-JEPA has one,
                V-JEPA one per mask type.
            zero_init_mask_tokens: start the mask tokens at zero, as V-JEPA does, rather than at std 0.02 as I-JEPA.
        """

        super().__init__()

        self.input_projection = nn.Linear(embedding_dimension, dimension)
        self.mask_token = nn.Parameter(torch.zeros(num_mask_tokens, 1, dimension))

        if not self.use_rope:
            position_embedding = encoder.get_pos_embed(dimension, grid_size, num_time_steps)
            self.register_buffer("position_embedding", position_embedding.unsqueeze(0))  # [1, N, P]

        rope_grid_size = grid_size if self.use_rope else None
        self.blocks = nn.ModuleList(
            [
                encoder.Block(dimension, num_heads, rope_grid_size=rope_grid_size, heads_key="predictor_num_heads")
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dimension)
        self.output_projection = nn.Linear(dimension, embedding_dimension)

        self.apply(encoder.init_weights)
        if not zero_init_mask_tokens:
            nn.init.trunc_normal_(self.mask_token, std=0.02)
        encoder.rescale_blocks(self.blocks)

    def forward(
        self, context: torch.Tensor, positions: Positions | None = None, conditioning: torch.Tensor | None = None
    ) -> torch.Tensor:
        """context [B, K, P] -> the predicted embeddings at the target positions, [B, M, P]."""

        assert positions is not None
        context_idx, target_idx, mask_index = positions
        batch = context.size(0)
        num_targets = target_idx.size(1)

        x = self.input_projection(context)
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


class RopeTransformerPredictor(TransformerPredictor):
    """The transformer with 3D RoPE instead of sin-cos positions, so it carries over to another clip length."""

    use_rope = True


class CausalAttention(nn.Module):
    """Self-attention over time steps in which a step sees only itself and earlier steps."""

    def __init__(self, dimension: int, num_heads: int, head_dimension: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.dropout = dropout
        self.norm = nn.LayerNorm(dimension)
        self.to_qkv = nn.Linear(dimension, num_heads * head_dimension * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(num_heads * head_dimension, dimension), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, T, D] -> [B, T, D]."""

        queries, keys, values = (
            part.unflatten(-1, (self.num_heads, -1)).transpose(1, 2) for part in self.to_qkv(self.norm(x)).chunk(3, -1)
        )
        dropout = self.dropout if self.training else 0.0
        attended = F.scaled_dot_product_attention(queries, keys, values, dropout_p=dropout, is_causal=True)
        out: torch.Tensor = self.to_out(attended.transpose(1, 2).flatten(2))
        return out


class ConditionalBlock(nn.Module):
    """A transformer block whose two norms are shifted and scaled by the conditioning (AdaLN-zero).

    The layer that reads the conditioning starts at zero, so at first each block passes its input through unchanged.
    """

    def __init__(self, dimension: int, num_heads: int, head_dimension: int, mlp_dimension: int, dropout: float) -> None:
        super().__init__()
        self.attn = CausalAttention(dimension, num_heads, head_dimension, dropout)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, mlp_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dimension, dimension),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(dimension, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dimension, elementwise_affine=False, eps=1e-6)
        modulation = nn.Linear(dimension, 6 * dimension)
        nn.init.zeros_(modulation.weight)
        nn.init.zeros_(modulation.bias)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), modulation)

    def forward(self, x: torch.Tensor, conditioning: torch.Tensor) -> torch.Tensor:
        """x, conditioning [B, T, D] -> [B, T, D]."""

        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN_modulation(conditioning).chunk(6, dim=-1)
        x = x + gate1 * self.attn(self.norm1(x) * (1 + scale1) + shift1)
        return x + gate2 * self.mlp(self.norm2(x) * (1 + scale2) + shift2)


class CausalTransformer(nn.Module):
    """Conditional blocks over the frames of a window, each of which has a learned position."""

    def __init__(
        self,
        dimension: int,
        history_size: int,
        depth: int,
        num_heads: int,
        head_dimension: int,
        mlp_dimension: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, history_size, dimension))
        self.layers = nn.ModuleList(
            ConditionalBlock(dimension, num_heads, head_dimension, mlp_dimension, dropout) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(dimension)

    def forward(self, x: torch.Tensor, conditioning: torch.Tensor) -> torch.Tensor:
        """x, conditioning [B, T, D] with T <= history_size -> [B, T, D]."""

        x = x + self.pos_embedding[:, : x.size(1)]
        for layer in self.layers:
            x = layer(x, conditioning)
        out: torch.Tensor = self.norm(x)
        return out


class CausalAdaLNPredictor(nn.Module):
    """LeWM's predictor: one vector per frame, and a conditioning that shifts and scales the layer norms.

    A frame sees itself and earlier frames.
    """

    requires: str | None = "conditioning"

    def __init__(
        self,
        embedding_dimension: int,
        conditioning_dimension: int,
        history_size: int,
        depth: int,
        num_heads: int,
        head_dimension: int,
        mlp_dimension: int,
        dropout: float,
        output_hidden: int,
    ) -> None:
        """
        Args:
            conditioning_dimension: C, the width of the conditioning.
            history_size: the most frames it can be given.
            output_hidden: width of the hidden layer of the MLP that ends it.
        """

        super().__init__()
        self.conditioning_encoder = nn.Sequential(
            nn.Linear(conditioning_dimension, conditioning_dimension),
            nn.Linear(conditioning_dimension, 4 * embedding_dimension),
            nn.SiLU(),
            nn.Linear(4 * embedding_dimension, embedding_dimension),
        )
        self.transformer = CausalTransformer(
            embedding_dimension, history_size, depth, num_heads, head_dimension, mlp_dimension, dropout
        )
        self.output_projection = MLPProjector(embedding_dimension, [output_hidden], nn.GELU, embedding_dimension)

    def forward(
        self, context: torch.Tensor, positions: Positions | None = None, conditioning: torch.Tensor | None = None
    ) -> torch.Tensor:
        """context [B, T, P], conditioning [B, T, C] -> [B, T, P]; entry t is the guess for frame t + 1."""

        assert conditioning is not None
        out: torch.Tensor = self.output_projection(self.transformer(context, self.conditioning_encoder(conditioning)))
        return out


class BlockCausalPredictor(nn.Module):
    """V-JEPA 2-AC's predictor: many tokens per frame, and the action and the state as two more.

    A token sees its own frame and earlier ones.
    """

    requires: str | None = "conditioning"

    def __init__(
        self,
        grid_size: int,
        embedding_dimension: int,
        dimension: int,
        depth: int,
        num_heads: int,
        action_dimension: int,
        state_dimension: int,
    ) -> None:
        """
        Args:
            dimension: width of the blocks.
            action_dimension: how many columns of the conditioning are the action; they come first.
            state_dimension: how many are the state.
        """

        super().__init__()

        self.tokens_per_frame = grid_size * grid_size
        self.input_projection = nn.Linear(embedding_dimension, dimension)
        self.action_encoder = nn.Linear(action_dimension, dimension)
        self.state_encoder = nn.Linear(state_dimension, dimension)

        self.blocks = nn.ModuleList(
            [
                encoder.Block(dimension, num_heads, rope_grid_size=grid_size, heads_key="predictor_num_heads")
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dimension)
        self.output_projection = nn.Linear(dimension, embedding_dimension)

        self.apply(encoder.init_weights)
        encoder.rescale_blocks(self.blocks)

    def forward(
        self, context: torch.Tensor, positions: Positions | None = None, conditioning: torch.Tensor | None = None
    ) -> torch.Tensor:
        """context [B, T, N, P], conditioning [B, T, C] -> [B, T, N, P]; entry t is the guess for frame t + 1."""

        assert conditioning is not None
        batch, steps, tokens, _ = context.shape
        if tokens != self.tokens_per_frame:
            raise ValueError(
                f"each frame has {tokens} tokens, but the predictor was built for {self.tokens_per_frame}: the "
                "positions of its attention are those of that grid."
            )
        group = tokens + 2  # action + state + frame tokens for each step

        x = self.input_projection(context)  # [B, T, N, P]
        actions, states = conditioning.split([self.action_encoder.in_features, self.state_encoder.in_features], dim=-1)
        a = self.action_encoder(actions).unsqueeze(2)  # [B, T, 1, P]
        s = self.state_encoder(states).unsqueeze(2)
        x = torch.cat([a, s, x], dim=2).flatten(1, 2)  # [B, T * group, P]

        device = context.device
        step = torch.arange(steps, device=device).repeat_interleave(group)  # [T * group]
        within = torch.cat([torch.zeros(2, device=device, dtype=torch.long), torch.arange(tokens, device=device)])
        token_idx = (step * tokens + within.repeat(steps)).expand(batch, -1)

        # block-causal i.e. a token may attend another if the other's step is not after its own
        attn_mask = step[:, None] >= step[None, :]  # [T * group, T * group]

        for block in self.blocks:
            x = block(x, token_idx, attn_mask)

        x = x.view(batch, steps, group, -1)[:, :, 2:]  # drop action and state outputs: [B, T, N, P]
        return self.output_projection(self.norm(x))
