"""How a batch of samples becomes what the model sees, each chosen by its name in the config."""

import math
from collections.abc import Sequence
from typing import Any, NamedTuple, Protocol

import torch
from torch import Tensor
from torch.utils.data import Dataset, default_collate

from jepa_playground.config import outside_code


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
        inputs: images [B, 3, H, W], clips [B, 3, T, H, W], V views of each image [B * V, 3, H, W] with those of an
            image next to each other, or windows of frames [B, T, 3, H, W].
        labels: [B], or [B * V] for views, or None for data without any.
        masks: the masks of each input, empty for a method that has none.
        conditioning: [B, T - 1, C], what is known and done at each frame of a window but the last, or None. Row t is
            of frame t and leads to frame t + 1.
    """

    inputs: Tensor
    labels: Tensor | None
    masks: list[Mask]
    conditioning: Tensor | None = None


class ViewMaker(Protocol):
    """What every entry of `VIEWS` is: a class whose instances make the batches of the training loader.

    Its constructor is given the settings of the config's views section, and if it takes them grid_size (patches along
    a side), num_time_steps (tubelets along a clip, 1 for an image) and conditioning_columns (the columns of a window
    that make its conditioning, in order). One without num_time_steps is for images alone.

    One that provides None also has num_views, the views of each image. A batch must hold all the views of one image
    before those of the next, which is checked only through its labels. One that provides "conditioning" has num_frames,
    the frames of a window. Its samples are windows of that many, as `data.episodes.EpisodeDataset` gives them;
    the pixels of V-JEPA 2-AC's are normalised already, in float32. A window must not cross an episode boundary, which
    cannot be checked from the batch.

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


class CheckedViews:
    """A view maker whose batches a model can train on: one that `check_masks`, `check_augmented` or `check_windows`
    refuses is never returned.

    `components.build_views` puts every view maker in one, and this is the training loader's collate_fn.
    """

    def __init__(self, maker: ViewMaker, name: str, tokens_per_input: int, conditioning_dimension: int = 0) -> None:
        """
        Args:
            name: the config's views.type, for the errors.
            tokens_per_input: how many tokens the encoder makes of an input.
            conditioning_dimension: C, the width of the conditioning the method takes.
        """

        self.maker = maker
        self.name = name
        self.tokens_per_input = tokens_per_input
        self.num_masks = maker.num_masks
        self.num_views = getattr(maker, "num_views", 1)
        self.num_frames = getattr(maker, "num_frames", 1)
        self.conditioning_dimension = conditioning_dimension

    def wrap(self, dataset: Dataset) -> Dataset:
        """Returns the dataset to draw the samples from."""

        with outside_code("views.type", self.name):
            return self.maker.wrap(dataset)

    def __call__(self, samples: list) -> Batch:
        """Returns the batch the view maker makes of samples.

        Raises:
            ValueError: if it is not a `Batch`, `check_masks` refuses its masks, `check_augmented` its views or
                `check_windows` its windows.
            OutsideError: if a view maker from outside the package raises an error.
        """

        with outside_code("views.type", self.name):
            batch = self.maker(samples)
        try:
            if not isinstance(batch, Batch):
                raise ValueError(f"it must be a views.Batch, not {type(batch).__name__}.")
            check_masks(batch.masks, self.num_masks, len(batch.inputs), self.tokens_per_input)
            if self.maker.provides is None:
                check_augmented(batch, len(samples), self.num_views)
            elif self.maker.provides == "conditioning":
                check_windows(batch, len(samples), self.num_frames, self.conditioning_dimension)
        except ValueError as error:
            raise ValueError(f"views.type is {self.name!r}, which made a batch that cannot be used: {error}") from None
        return batch


class MaskedViews:
    """The base of a masking scheme, which only has to write `sample_masks`."""

    provides: str | None = "positions"
    num_masks = 1

    def wrap(self, dataset: Dataset) -> Dataset:
        """Returns dataset as it is."""

        return dataset

    def sample_masks(self, batch_size: int) -> list[Mask]:
        """Returns num_masks masks for batch_size inputs, drawn from torch's generator so that a seed repeats them.

        `check_masks` says what a mask must hold.
        """

        raise NotImplementedError(f"{type(self).__name__} has no sample_masks, which a masking scheme needs")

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


class RepeatedItems(Dataset):
    """Each item is (views [V, C, H, W], label): V draws of the same item of an augmented dataset."""

    def __init__(self, dataset: Dataset, num_views: int) -> None:
        self.dataset = dataset
        self.num_views = num_views

    def __len__(self) -> int:
        return len(self.dataset)  # type: ignore[arg-type]

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        draws = [self.dataset[index] for _ in range(self.num_views)]
        return torch.stack([image for image, _ in draws]), draws[0][1]


class AugmentedViews:
    """LeJEPA's views: num_views copies of each image, each with its own draw of data.augmentations."""

    provides: str | None = None
    num_masks = 0

    def __init__(self, num_views: int = 4) -> None:
        """
        Raises:
            ValueError: if num_views is below 1.
        """

        if num_views < 1:
            raise ValueError(f"views.num_views is {num_views}, but an image needs at least one view.")
        self.num_views = num_views

    def wrap(self, dataset: Dataset) -> Dataset:
        """Returns dataset with num_views draws of an item in each."""

        return RepeatedItems(dataset, self.num_views)

    def __call__(self, samples: list) -> Batch:
        """Batches (views [V, C, H, W], label) pairs, with the label repeated for each view."""

        inputs, labels = default_collate(samples)
        return Batch(inputs.flatten(0, 1), labels.repeat_interleave(inputs.size(1)), [])


class WindowViews:
    """Runs of consecutive frames of an episode with what is known and done at each, as the dataset has cut them."""

    provides: str | None = "conditioning"
    num_masks = 0

    def __init__(self, num_frames: int, conditioning_columns: Sequence[str]) -> None:
        """
        Args:
            num_frames: T, the frames of a window, the one predicted last included.
            conditioning_columns: the columns of a window set side by side as its conditioning.
        """

        self.num_frames = num_frames
        self.conditioning_columns = conditioning_columns

    def wrap(self, dataset: Dataset) -> Dataset:
        """Returns dataset as it is."""

        return dataset

    def __call__(self, samples: list) -> Batch:
        """Batches windows, dicts of "pixels" [T, H, W, 3] and columns [T, ...], without the last row of a column."""

        windows = default_collate(samples)
        columns = [windows[name][:, : self.num_frames - 1].float() for name in self.conditioning_columns]
        return Batch(windows["pixels"].movedim(-1, -3), None, [], torch.cat(columns, dim=-1))


VIEWS: dict[str, type[ViewMaker]] = {
    "multiblock": MultiBlockViews,
    "multiblock_3d": MultiBlock3DViews,
    "augmented": AugmentedViews,
    "windows": WindowViews,
}


def _form(value: Any) -> str:
    """Returns the shape of a tensor, or the type of anything else, for an error."""

    return f"shape {list(value.shape)}" if isinstance(value, Tensor) else f"type {type(value).__name__}"


def check_augmented(batch: Batch, num_images: int, num_views: int) -> None:
    """Raises ValueError unless batch has num_views views of each of num_images images, an image's next to each other.

    The labels tell: those of an image's views are the same.
    """

    inputs, labels = batch.inputs, batch.labels
    total = num_views * num_images
    if not isinstance(inputs, Tensor) or inputs.ndim == 0 or len(inputs) != total:
        raise ValueError(
            f"its inputs have {_form(inputs)}, but must be a tensor of {total} views: num_views is {num_views}, for "
            f"each of {num_images} images."
        )
    if labels is None:
        return
    if not isinstance(labels, Tensor) or labels.shape != (total,):
        raise ValueError(f"its labels have {_form(labels)}, but must be a tensor of {total}, one for each view.")
    of_image = labels.view(num_images, num_views)
    if (of_image != of_image[:, :1]).any():
        raise ValueError("the views of an image must be next to each other, but their labels differ.")


def check_windows(batch: Batch, num_windows: int, num_frames: int, conditioning_dimension: int) -> None:
    """Raises ValueError unless batch has num_windows windows of num_frames frames, and a row of conditioning for each
    frame but the last.
    """

    inputs, conditioning = batch.inputs, batch.conditioning
    if not isinstance(inputs, Tensor) or inputs.ndim != 5 or inputs.shape[:3] != (num_windows, num_frames, 3):
        raise ValueError(
            f"its inputs have {_form(inputs)}, but must be a tensor [{num_windows}, {num_frames}, 3, H, W]: num_frames "
            f"is {num_frames}, for each of {num_windows} windows."
        )
    if inputs.dtype not in (torch.uint8, torch.float32):
        raise ValueError(f"its inputs are {inputs.dtype}, but must be torch.uint8, or torch.float32 if normalised.")
    expected = (num_windows, num_frames - 1, conditioning_dimension)
    if not isinstance(conditioning, Tensor) or conditioning.shape != expected:
        raise ValueError(
            f"its conditioning has {_form(conditioning)}, but must be a tensor {list(expected)}: for each window, a "
            f"row of {conditioning_dimension} numbers for every frame but the last."
        )
    if conditioning.dtype != torch.float32:
        raise ValueError(f"its conditioning is {conditioning.dtype}, but must be torch.float32.")


def check_masks(masks: Sequence[Mask], num_masks: int, batch_size: int, tokens_per_input: int) -> None:
    """Raises ValueError unless there are num_masks masks a model can train on, each for batch_size inputs.

    Every index tensor has a row per input, of at least one token and none twice. The targets of a mask have one size.
    A target may share tokens with the context, but an input must have one to predict that is not in its context.

    Args:
        tokens_per_input: what every index must be below.
    """

    if not isinstance(masks, list | tuple) or not all(isinstance(mask, Mask) for mask in masks):
        raise ValueError("its masks must be a list of views.Mask.")
    if len(masks) != num_masks:
        raise ValueError(f"num_masks is {num_masks}, but its number of masks is {len(masks)}.")

    for number, (context_idx, target_idxs) in enumerate(masks):
        if not isinstance(target_idxs, list | tuple) or len(target_idxs) == 0:
            raise ValueError(f"target_idxs of mask {number} must be a list with a tensor for each target.")
        named = {"context_idx": context_idx, **{f"target_idxs[{i}]": idx for i, idx in enumerate(target_idxs)}}
        for name, idx in named.items():
            _check_indices(f"{name} of mask {number}", idx, batch_size, tokens_per_input)
        sizes = [idx.size(1) for idx in target_idxs]
        if len(set(sizes)) > 1:
            raise ValueError(f"the targets of mask {number} have {sizes} tokens, but must all have the same number.")
        if _visible(context_idx, target_idxs).all(dim=1).any():
            raise ValueError(f"mask {number} has an input whose targets are all in its context, so it hides nothing.")


def _check_indices(name: str, idx: Tensor, batch_size: int, tokens_per_input: int) -> None:
    """Raises ValueError, starting with name, unless idx is a [batch_size, n] tensor of different tokens in each row."""

    if not isinstance(idx, Tensor) or idx.dtype != torch.long:
        found = idx.dtype if isinstance(idx, Tensor) else type(idx).__name__
        raise ValueError(f"{name} must be a tensor of token indices, of dtype torch.int64, not {found}.")
    if idx.ndim != 2 or len(idx) != batch_size or idx.size(1) == 0:
        raise ValueError(
            f"{name} has shape {list(idx.shape)}, but must have {batch_size} rows, one for each input of the batch, "
            "of at least one token."
        )
    ordered = idx.sort(dim=1).values
    lowest, highest = int(ordered[:, 0].min()), int(ordered[:, -1].max())
    if lowest < 0 or highest >= tokens_per_input:
        raise ValueError(
            f"{name} has the index {lowest if lowest < 0 else highest}, outside 0 to {tokens_per_input - 1}, "
            "the tokens of an input."
        )
    if (ordered[:, 1:] == ordered[:, :-1]).any():
        raise ValueError(f"{name} has a token twice for one input.")


def _visible(context_idx: Tensor, target_idxs: Sequence[Tensor]) -> Tensor:
    """Returns which of the tokens of every target, side by side, are in the context of their input."""

    targets = torch.cat(list(target_idxs), dim=1)
    size = int(max(context_idx.max(), targets.max())) + 1
    shown = context_idx.new_zeros(len(context_idx), size, dtype=torch.bool).scatter_(1, context_idx, True)
    return shown.gather(1, targets)


def visible_share(masks: Sequence[Mask]) -> float:
    """Returns the share of the tokens to predict that the context already shows."""

    return torch.cat([_visible(*mask).flatten() for mask in masks]).float().mean().item()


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
