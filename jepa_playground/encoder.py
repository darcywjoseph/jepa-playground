"""Vision Transformer (ViT) encoder. turns an image into a list of vectors, one vector per image patch.

B = batch size
N = number of patches in a full image (grid_size * grid_size)
K = number of patches actually kept (after masking)
D = embedding dimension
"""

import dataclasses
import math
from collections.abc import Callable
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import StochasticDepth


def get_1d_pos_embed(embedding_dimension: int, positions: torch.Tensor) -> torch.Tensor:
    """Calculate sin, cos positional embeddings at two 'speeds' for a list of 1D positions."""

    half = embedding_dimension // 2
    # frequenxies 1, 1/10000^(1/half), ..., 1/10000^((half-1)/half)
    omega = 1.0 / (10000 ** (torch.arange(half, dtype=torch.float32) / half))
    angles = positions.float()[:, None] * omega[None, :]  # [M, half]

    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)  # [M, embedding_dimension]


def get_2d_pos_embed(embedding_dimension: int, grid_size: int) -> torch.Tensor:
    """
    Build positional embeddigs for a square grid of patches via the 1D sin,
        cos embeddings of each patches row and column.

    Raises:
        ValueError: if embedding_dimension is not divisible by 4 (two axes, a sin and a cos half each).
    """

    if embedding_dimension % 4:
        raise ValueError(f"embedding_dimension is {embedding_dimension}. It must be divisible by 4 for 2D positions.")

    (
        rows,
        cols,
    ) = torch.meshgrid(torch.arange(grid_size), torch.arange(grid_size), indexing="ij")
    row_embedding = get_1d_pos_embed(embedding_dimension // 2, rows.flatten())
    col_embedding = get_1d_pos_embed(embedding_dimension // 2, cols.flatten())

    return torch.cat([row_embedding, col_embedding], dim=1)


def get_3d_pos_embed(embedding_dimension: int, grid_size: int, num_time_steps: int) -> torch.Tensor:
    """Build positional embeddings for a video patches.

    Each axis gets an equal share of the dimensions.
    The share is rounded up to an even number, so the result is cut back to embedding_dimension.

    Args:
        embedding_dimension: numbers per patch.
        grid_size: patches along one side of a frame.
        num_time_steps: number of tubelets along time (num_frames // tubelet_size).

    Returns:
        Embeddings with shape [num_time_steps * grid_size * grid_size, embedding_dimension],
        ordered by time, then row.
    """

    times, rows, cols = torch.meshgrid(
        torch.arange(num_time_steps), torch.arange(grid_size), torch.arange(grid_size), indexing="ij"
    )

    axis_dimension = math.ceil(embedding_dimension / 6) * 2
    time_embedding = get_1d_pos_embed(axis_dimension, times.flatten())
    row_embedding = get_1d_pos_embed(axis_dimension, rows.flatten())
    col_embedding = get_1d_pos_embed(axis_dimension, cols.flatten())

    embedding = torch.cat([time_embedding, row_embedding, col_embedding], dim=1)
    return embedding[:, :embedding_dimension]


def get_pos_embed(embedding_dimension: int, grid_size: int, num_time_steps: int = 1) -> torch.Tensor:
    """route to 2d or 3d position embeddings.

    Args:
        embedding_dimension: numbers per patch.
        grid_size: patches along one side of an image or frame.
        num_time_steps: tubelets along time. 1 means an image.

    Returns:
        Embeddings of shape [N, embedding_dimension].
    """

    if num_time_steps == 1:
        return get_2d_pos_embed(embedding_dimension, grid_size)

    return get_3d_pos_embed(embedding_dimension, grid_size, num_time_steps)


def gather_tokens(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Select a subset of tokens for each sample in a batch.

    Args:
        x: Tokens. (shape [B, N, D])
        idx: index of token to keep. shape [B,K]. Each row can pick different patches.

    Returns:
        tensor of shape [B, K, D] containing the selected tokens.
    """

    # [B, K, D] - gather neex idx to have same num of dims as x.
    idx = idx.unsqueeze(-1).expand(-1, -1, x.size(-1))
    return torch.gather(x, dim=1, index=idx)  # [B, K, D]


def rotate(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Rotatry position embedding (RoPE) along one axis.

    pairs of numbers (0,1), (2,3), ... are treated as 2D points and rotated by angle = position * frequency.
    Each pair has its own frequency, fast to slow.

    Args:
        x: queries or keys, shape [B, heads, N, d]. d is even.
        positions: position of each token along the axis, shape [B, N].

    Return:
        Rotated x, same shape and dtype.
    """

    half = x.size(-1) // 2
    omega = 1.0 / (10000 ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
    angles = positions.float()[:, None, :, None] * omega  # [B, 1, N, half]

    # repeat_interleave gives both numbers of a pair their pair's angle. The official V-JEPA 2 code uses .repeat,
    # which mismatches them, and keeps it so its released checkpoints still load.
    cos = angles.cos().repeat_interleave(2, dim=-1)  # [B, 1, N, d]
    sin = angles.sin().repeat_interleave(2, dim=-1)  # [B, 1, N, d]

    a, b = x[..., 0::2], x[..., 1::2]
    swapped = torch.stack([-b, a], dim=-1).flatten(-2)
    # the angles stay float32, as bfloat16 would round those of far positions; the result keeps x's dtype.
    return (x * cos + swapped * sin).to(x.dtype)


def rotate_3d(x: torch.Tensor, token_idx: torch.Tensor, grid_size: int) -> torch.Tensor:
    """3D-RoPE: split each head into time, row and column chunks and rotate each chunk by that axis's position.

    Args:
        x: queries or keys, shape [B, heads, N, d].
        token_idx: index of each token in the full video, shape [B, N]. Ordered time, then row, then column.
        grid_size: patches along one side of a frame.

    Returns:
        Rotated x, same shape. Leftover numbers (d not divisible by 6) are left unrotated.
    """

    tokens_per_frame = grid_size * grid_size
    axis_positions = (
        token_idx // tokens_per_frame,  # time
        token_idx % tokens_per_frame // grid_size,  # row
        token_idx % grid_size,  # column
    )

    chunk = (x.size(-1) // 3) // 2 * 2
    chunks = [rotate(x[..., i * chunk : (i + 1) * chunk], positions) for i, positions in enumerate(axis_positions)]
    return torch.cat([*chunks, x[..., 3 * chunk :]], dim=-1)


class PatchEmbedding(nn.Module):
    """Cuts an image into patches, or a video into tubes when given a tubelet_size, and embeds each into a vector."""

    def __init__(
        self, patch_size: int, input_channels: int, embedding_dimension: int, tubelet_size: int | None = None
    ) -> None:
        super().__init__()
        self.projection: nn.Conv2d | nn.Conv3d
        if tubelet_size is None:
            self.projection = nn.Conv2d(input_channels, embedding_dimension, patch_size, stride=patch_size)
        else:
            tube = (tubelet_size, patch_size, patch_size)
            self.projection = nn.Conv3d(input_channels, embedding_dimension, tube, stride=tube)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns tokens [B, N, D] for images [B, C, H, W], or for videos [B, C, T, H, W]."""

        x = self.projection(x)  # [B, D, H/patch_size, W/patch_size], with T/tubelet_size before H for a video
        return x.flatten(2).transpose(1, 2)  # [B, N, D]


class Attention(nn.Module):
    """Multi-head self-attention module."""

    def __init__(
        self,
        embedding_dimension: int,
        num_heads: int,
        rope_grid_size: int | None = None,
        heads_key: str = "num_heads",
    ) -> None:
        """
        Args:
            heads_key: the config key that sets num_heads, for the error.
        """

        super().__init__()

        # rotate_3d gives each of the three axes an even share of a head, so smaller heads would get no position.
        if rope_grid_size is not None and embedding_dimension // num_heads < 6:
            raise ValueError(
                f"RoPE needs at least 6 numbers per head, got {embedding_dimension} // {num_heads} = "
                f"{embedding_dimension // num_heads}. Raise the dimension or lower {heads_key}."
            )

        self.num_heads = num_heads
        self.rope_grid_size = rope_grid_size  # None = no RoPE
        self.qkv = nn.Linear(embedding_dimension, embedding_dimension * 3)  # queries, key and values
        self.project = nn.Linear(embedding_dimension, embedding_dimension)

    def forward(
        self,
        x: torch.Tensor,
        token_idx: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns atteneded tokens with same shape as input tokens – [B, N, D].

        token_idx is required when RoPE is on: it says where each token sits in the video. It may be shorter
        than N, and then covers the last tokens.

        Raises:
            ValueError: if RoPE is on and token_idx is None.
        """

        batch, tokens, dimension = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, dimension // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # [B, heads, K, D/heads]

        if self.rope_grid_size is not None:
            if token_idx is None:
                raise ValueError("RoPE needs token_idx, the position of each token in the full image or video.")
            # only q and k are rotated: position should change who attends to whom, not the values passed along.
            # leading tokens without a position, such as a class token, are not rotated.
            prefix = tokens - token_idx.size(1)
            q, k = (
                torch.cat([part[:, :, :prefix], rotate_3d(part[:, :, prefix:], token_idx, self.rope_grid_size)], dim=2)
                for part in (q, k)
            )

        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)  # softmax(q @ K^T / sqrt(d)) @ v
        x = x.transpose(1, 2).reshape(batch, tokens, dimension)  # [B, N, D]

        return self.project(x)


class Block(nn.Module):
    """transformer block with attention and MLP layers, both with residual connections."""

    def __init__(
        self,
        embedding_dimension: int,
        num_heads: int,
        rope_grid_size: int | None = None,
        drop_path: float = 0.0,
        norm_eps: float = 1e-5,
        heads_key: str = "num_heads",
    ) -> None:
        super().__init__()

        self.norm1 = nn.LayerNorm(embedding_dimension, eps=norm_eps)
        self.attention = Attention(embedding_dimension, num_heads, rope_grid_size, heads_key)
        self.norm2 = nn.LayerNorm(embedding_dimension, eps=norm_eps)
        hidden = 4 * embedding_dimension
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dimension, hidden), nn.GELU(), nn.Linear(hidden, embedding_dimension)
        )
        # in training, drops each residual branch for a whole sample with probability drop_path.
        self.drop_path = StochasticDepth(drop_path, mode="row")

    def forward(
        self,
        x: torch.Tensor,
        token_idx: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass, returns tokens with the same shape as x, [B, N, D].

        attn_mask ([N, N], True = may attend) limits which tokens each token can see; None means all.
        """

        x = x + self.drop_path(self.attention(self.norm1(x), token_idx, attn_mask))
        return x + self.drop_path(self.mlp(self.norm2(x)))


def init_weights(module: nn.Module) -> None:
    """Apply standard ViT initialisation to a module.

    Args:
        module: a nn.Module.
    """

    if isinstance(module, (nn.Linear, nn.Conv2d, nn.Conv3d)):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.zeros_(module.bias)
        nn.init.ones_(module.weight)


def rescale_blocks(blocks: nn.ModuleList) -> None:
    """Divides the last weight of each block's attention and MLP by sqrt(2 * layer), counting layers from 1.

    Each block adds its output to the residual stream, so deeper blocks start smaller to keep its size steady.
    """

    with torch.no_grad():
        for layer, block in enumerate(cast(list[Block], blocks), start=1):
            block.attention.project.weight.div_(math.sqrt(2 * layer))
            cast(nn.Linear, block.mlp[-1]).weight.div_(math.sqrt(2 * layer))


@dataclasses.dataclass(frozen=True)
class Pool:
    """One way to make the tokens of an encoder one.

    Attributes:
        summary: what it does in one line, for the parts command.
        reduce: maps the tokens [B, N, D] to [B, 1, D].
        needs_class_token: the encoder has to put a class token in front of the patch tokens.
    """

    summary: str
    reduce: Callable[[torch.Tensor], torch.Tensor]
    needs_class_token: bool

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        """Returns one token for each input, [B, 1, D], from its tokens [B, N, D]."""

        return self.reduce(tokens)


CLASS_TOKEN = Pool(
    "Takes the class token, which the encoder then puts in front of the patch tokens.",
    lambda tokens: tokens[:, :1],
    needs_class_token=True,
)
MEAN = Pool("Averages the patch tokens.", lambda tokens: tokens.mean(dim=1, keepdim=True), needs_class_token=False)


class VisionTransformer(nn.Module):
    """A vision transformer over the patches of an image or clip, with sin-cos positions unless they are learned."""

    position_embedding: torch.Tensor  # absent with RoPE unless positions are learned
    class_token: nn.Parameter | None

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        embedding_dimension: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        num_frames: int = 1,
        tubelet_size: int = 2,
        use_rope: bool = False,
        class_token: bool = False,
        learned_positions: bool = False,
        drop_path: float = 0.0,
        norm_eps: float = 1e-5,
        rescale: bool = True,
    ) -> None:
        """
        Args:
            class_token: put a learned token in front of the patch tokens, so the output is [B, 1 + K, D].
            learned_positions: add a trained position table to the patches in place of the fixed sin-cos one.
            drop_path: stochastic depth rate of the last block; it rises linearly from 0 at the first.
            norm_eps: the epsilon of every layer norm. Hugging Face's ViT, which LeWM uses, has 1e-12.
            rescale: shrink deeper blocks at initialisation with rescale_blocks, as the official I-JEPA and V-JEPA
                code does. The timm and Hugging Face ViTs that LeJEPA and LeWM use do not.

        Raises:
            ValueError: if image_size is not a multiple of patch_size, or a clip's num_frames of tubelet_size.
        """

        super().__init__()

        if image_size % patch_size:
            raise ValueError(f"image_size {image_size} is not a multiple of patch_size {patch_size}.")
        if num_frames > 1 and num_frames % tubelet_size:
            raise ValueError(f"num_frames {num_frames} is not a multiple of tubelet_size {tubelet_size}.")

        self.input_size = (image_size, image_size) if num_frames == 1 else (num_frames, image_size, image_size)
        self.grid_size = image_size // patch_size
        self.num_time_steps = num_frames // tubelet_size if num_frames > 1 else 1
        self.num_patches = self.num_time_steps * self.grid_size**2
        self.adds_positions = learned_positions or not use_rope

        tubelet = tubelet_size if num_frames > 1 else None
        self.patch_embedding = PatchEmbedding(patch_size, 3, embedding_dimension, tubelet)

        # RoPE adds position inside attention instead, so no position buffer (which also lets checkpoints
        # load at a different image_size / num_frames).
        if not use_rope and not learned_positions:
            position_embedding = get_pos_embed(embedding_dimension, self.grid_size, self.num_time_steps)
            self.register_buffer("position_embedding", position_embedding.unsqueeze(0))  # [1, N, D]

        rope_grid_size = self.grid_size if use_rope else None
        self.blocks = nn.ModuleList(
            [
                Block(embedding_dimension, num_heads, rope_grid_size=rope_grid_size, drop_path=rate, norm_eps=norm_eps)
                for rate in torch.linspace(0, drop_path, depth).tolist()
            ]
        )
        self.norm = nn.LayerNorm(embedding_dimension, eps=norm_eps)

        self.apply(init_weights)
        if rescale:
            rescale_blocks(self.blocks)
        self.class_token = nn.Parameter(torch.randn(1, 1, embedding_dimension) * 1e-6) if class_token else None
        if learned_positions:
            table = torch.empty(1, self.num_patches, embedding_dimension)
            self.position_embedding = nn.Parameter(nn.init.trunc_normal_(table, std=0.02))

    def forward(self, x: torch.Tensor, keep_idx: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass through ViT. Encodes images.

        Args:
            x: Images of shape [B, C, H, W], or clips [B, C, T, H, W] for a model built with num_frames > 1.
            keep_idx: Optional patch indices to keep. if None, all N patches encoded.

        Returns:
            Patch embeddings of shape [B, K, D] (or [B, N, D] if keep_idx is None). With a class token it comes
            first and is never masked, so the shape is [B, 1 + K, D].

        Raises:
            ValueError: if the input size does not match the image_size and num_frames the model was built with.
        """

        if tuple(x.shape[2:]) != self.input_size:
            raise ValueError(
                f"input is {tuple(x.shape[2:])} but the model was built for {self.input_size}. "
                "Check image_size and num_frames against the data."
            )

        x = self.patch_embedding(x)

        if self.adds_positions:
            x = x + self.position_embedding

        if keep_idx is None:
            # every token kept: token i sits at position i.
            keep_idx = torch.arange(x.size(1), device=x.device).expand(x.size(0), -1)  # [B, N]
        else:
            x = gather_tokens(x, keep_idx)  # [B, K, D]

        if self.class_token is not None:
            x = torch.cat([self.class_token.expand(x.size(0), -1, -1), x], dim=1)

        for block in self.blocks:
            x = block(x, keep_idx)
        return self.norm(x)


def rope_vision_transformer(**options: Any) -> VisionTransformer:
    """The vision transformer with 3D RoPE instead of sin-cos positions, so it carries over to another clip length."""

    return VisionTransformer(use_rope=True, **options)
