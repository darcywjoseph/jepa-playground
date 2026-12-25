"""How a batch of samples becomes what the model sees, each chosen by its name in the config."""

import math
from collections.abc import Sequence
from typing import Any, NamedTuple, Protocol

import torch
from torch import Tensor
from torch.utils.data import Dataset, default_collate


class Mask(NamedTuple):
    """One split of each input's tokens into those the encoder is given and those to predict.

    Attributes:
        context_idx: the visible tokens, [B, K].
        target_idxs: the tokens to predict, one [B, M] per target, all of one M.
    """

    context_idx: Tensor
    target_idxs: list[Tensor]


class Batch(NamedTuple):
    """What a training step is given.

    Attributes:
        inputs: images [B, 3, H, W] or clips [B, 3, T, H, W].
        labels: [B], or None for data without any.
        masks: the masks of each input, empty for a method that has none.
        conditioning: [B, T - 1, C], what is known and done at each frame, or None.
    """

    inputs: Tensor
    labels: Tensor | None
    masks: list[Mask]
    conditioning: Tensor | None = None


class ViewMaker(Protocol):
    """What every entry of `VIEWS` is: a class whose instances are the training loader's collate_fn.

    Its constructor is given the settings of the config's views section, and grid_size (patches along a side) and
    num_time_steps (tubelets along a clip, 1 for an image) if it takes them. One without num_time_steps is for images
    alone.

    Attributes:
        provides: what a batch holds besides the inputs, "positions" for masks, "conditioning" or None.
        num_masks: masks per input, each of which gets its own mask token; 0 without masks.
    """

    provides: str | None
    num_masks: int

    def __init__(self, *args: Any, **kwargs: Any) -> None: ...

    def wrap(self, dataset: Dataset) -> Dataset:
        """Returns the dataset to draw the samples from."""

    def __call__(self, samples: list) -> Batch:
        """Makes a batch of samples of the dataset, such as (input, label) pairs."""


class MaskedViews:
    """The base of a masking scheme, which only has to write `sample_masks`."""

    provides: str | None = "positions"
    num_masks = 1

    def wrap(self, dataset: Dataset) -> Dataset:
        """Returns dataset as it is."""

        return dataset

    def sample_masks(self, batch_size: int) -> list[Mask]:
        """Returns num_masks masks for batch_size inputs, drawn from torch's generator so that a seed repeats them."""

        raise NotImplementedError

    def __call__(self, samples: list) -> Batch:
        """Batches (input, label) pairs and masks them."""

        inputs, labels = default_collate(samples)
        return Batch(inputs, labels, self.sample_masks(len(inputs)))


class MultiBlockViews(MaskedViews):
    """I-JEPA's masks: a context block per image, less the target blocks, each of which is a target of its own."""

    def __init__(
        self,
        grid_size: int,
        num_target_blocks: int = 4,
        target_scale: Sequence[float] = (0.15, 0.2),
        target_aspect_ratio: Sequence[float] = (0.75, 1.5),
        context_scale: Sequence[float] = (0.85, 1.0),
        min_keep: int = 4,
    ) -> None:
        """
        Args:
            target_scale: the range a target block's share of the image is drawn from.
            target_aspect_ratio: the range its height over width is drawn from.
            context_scale: the range the context block's share is drawn from, before the targets are cut out.
            min_keep: the fewest context tokens an image may be left with.
        """

        self.grid_size = grid_size
        self.num_target_blocks = num_target_blocks
        self.target_scale = target_scale
        self.target_aspect_ratio = target_aspect_ratio
        self.context_scale = context_scale
        self.min_keep = min_keep

    def _sample_block_size(self, scale: Sequence[float], aspect_ratio: Sequence[float]) -> tuple[int, int]:
        """Returns a (height, width) in patches covering about a share of the image drawn from scale."""

        area = uniform(*scale) * self.grid_size**2
        # as in the official code, a block never spans the whole grid.
        return block_size(area, aspect_ratio, self.grid_size - 1)

    def sample_masks(self, batch_size: int) -> list[Mask]:
        """Returns one mask with a target per block. Block sizes are shared by the batch and positions are not.

        Raises:
            RuntimeError: if the target blocks leave fewer than min_keep context tokens.
        """

        target_height, target_width = self._sample_block_size(self.target_scale, self.target_aspect_ratio)
        context_height, context_width = self._sample_block_size(self.context_scale, (1.0, 1.0))

        context_masks = []
        target_masks: list[list[Tensor]] = [[] for _ in range(self.num_target_blocks)]

        for _ in range(batch_size):
            # 20 is from the I-JEPA implementation. The official collator keeps the targets and lets the
            # context overlap them when no context fits. We redraw the targets, so the context never sees a target.
            for _ in range(20):
                targets = [block(self.grid_size, target_height, target_width) for _ in range(self.num_target_blocks)]
                covered = torch.stack(targets).any(dim=0)

                for _ in range(20):
                    context = block(self.grid_size, context_height, context_width) & ~covered
                    if context.sum() >= self.min_keep:
                        break
                else:
                    context = ~covered

                if context.sum() >= self.min_keep:
                    break
            else:
                raise RuntimeError(
                    f"target blocks of size {target_height}x{target_width} leave fewer than "
                    f"{self.min_keep} context tokens"
                )

            context_masks.append(context.flatten())
            for i, target in enumerate(targets):
                target_masks[i].append(target.flatten())

        return [Mask(stack_indices(context_masks), [stack_indices(masks) for masks in target_masks])]


class MultiBlock3DViews(MaskedViews):
    """V-JEPA's masks of a clip: blocks that run through every frame, merged into one target, and the rest as context.

    Each number of blocks and its scale make a mask of their own: the shipped configs have many small blocks and a few
    large ones.
    """

    def __init__(
        self,
        grid_size: int,
        num_time_steps: int,
        num_target_blocks: Sequence[int] = (8, 2),
        spatial_scales: Sequence[float] = (0.15, 0.7),
        target_aspect_ratio: Sequence[float] = (0.75, 1.5),
        min_keep: int = 4,
    ) -> None:
        """
        Args:
            num_target_blocks: how many blocks are merged into the target, for each mask.
            spatial_scales: the share of a frame that each of those blocks covers, for each mask.
            target_aspect_ratio: the range a block's height over width is drawn from.
            min_keep: the fewest context tokens a clip may be left with.

        Raises:
            ValueError: if num_target_blocks and spatial_scales are not lists of one length.
        """

        if not isinstance(num_target_blocks, Sequence) or len(num_target_blocks) != len(spatial_scales):
            raise ValueError(
                f"views.num_target_blocks is {num_target_blocks} and views.spatial_scales is {spatial_scales}, "
                "but each is a list with one number per mask."
            )

        self.grid_size = grid_size
        self.num_time_steps = num_time_steps
        self.num_masks = len(num_target_blocks)
        self.num_target_blocks = num_target_blocks
        self.spatial_scales = spatial_scales
        self.target_aspect_ratio = target_aspect_ratio
        self.min_keep = min_keep

    def _sample_mask(self, batch_size: int, num_blocks: int, scale: float) -> Mask:
        """Returns the mask whose target is num_blocks blocks, each covering scale of a frame."""

        height, width = block_size(scale * self.grid_size**2, self.target_aspect_ratio, self.grid_size)

        context_masks, target_masks = [], []

        for _ in range(batch_size):
            for _ in range(20):
                target = torch.stack([block(self.grid_size, height, width) for _ in range(num_blocks)]).any(dim=0)
                target = target.expand(self.num_time_steps, -1, -1)
                if (~target).sum() >= self.min_keep:
                    break
            else:
                raise RuntimeError(
                    f"target blocks of size {height}x{width} leave fewer than {self.min_keep} context tokens"
                )

            context_masks.append(~target.flatten())
            target_masks.append(target.flatten())

        return Mask(stack_indices(context_masks), [stack_indices(target_masks)])

    def sample_masks(self, batch_size: int) -> list[Mask]:
        """Returns a mask with one target for each number of blocks.

        Raises:
            RuntimeError: if a mask's blocks leave fewer than min_keep context tokens.
        """

        return [
            self._sample_mask(batch_size, num_blocks, scale)
            for num_blocks, scale in zip(self.num_target_blocks, self.spatial_scales, strict=True)
        ]


VIEWS: dict[str, type[ViewMaker]] = {"multiblock": MultiBlockViews, "multiblock_3d": MultiBlock3DViews}


def stack_indices(masks: list[Tensor]) -> Tensor:
    """Returns the indices set in each mask, [B, K]. K is the smallest count and a larger mask keeps a random K."""

    rows = [mask.nonzero().squeeze(-1) for mask in masks]
    keep = min(len(row) for row in rows)
    return torch.stack([row[torch.randperm(len(row))[:keep]].sort().values for row in rows])


def uniform(low: float, high: float) -> float:
    """Returns a random float drawn uniformly from the range [low, high]."""

    return low + torch.rand(1).item() * (high - low)


def block_size(area: float, aspect_ratio: Sequence[float], largest: int) -> tuple[int, int]:
    """Returns a (height, width) in patches of about area, each side from 1 to largest, at a random aspect ratio."""

    ratio = uniform(*aspect_ratio)
    height = round(math.sqrt(area * ratio))
    width = round(math.sqrt(area / ratio))
    return max(min(height, largest), 1), max(min(width, largest), 1)


def block(grid_size: int, height: int, width: int) -> Tensor:
    """Returns a [grid, grid] bool mask with one height by width block at a random position."""

    top = torch.randint(0, grid_size - height + 1, (1,)).item()
    left = torch.randint(0, grid_size - width + 1, (1,)).item()
    mask = torch.zeros(grid_size, grid_size, dtype=torch.bool)
    mask[top : top + height, left : left + width] = True
    return mask
