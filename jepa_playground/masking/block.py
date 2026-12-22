"""Multi-block masking for I-JEPA.

For each image, we pick:
    - target blocks which the model must predict
    - a context block with targets cut out, this is provided to the model as input.
"""

import torch
from torch.utils.data import default_collate

from jepa_playground.masking.common import block, block_size, stack_indices, uniform


class MultiBlockMaskCollator:
    """Batches image and label pairs with multi-block masks.

    Passed to dataloader to collate a batch of images into a single batch with multi-block masks.
    Each batch is [images, labels, context_idx, target_idxs].
    """

    def __init__(
        self,
        grid_size: int,
        num_target_blocks: int = 4,
        target_scale: tuple[float, float] = (0.15, 0.2),
        target_aspect_ratio: tuple[float, float] = (0.75, 1.5),
        context_scale: tuple[float, float] = (0.85, 1.0),
        min_keep: int = 4,
    ) -> None:

        self.grid_size = grid_size
        self.num_patches = grid_size * grid_size
        self.num_targets = num_target_blocks
        self.target_scale = target_scale
        self.target_aspect_ratio = target_aspect_ratio
        self.context_scale = context_scale
        self.min_keep = min_keep

    def _sample_block_size(self, scale: tuple[float, float], aspect_ratio: tuple[float, float]) -> tuple[int, int]:
        """Returns a (height, width) in patches covering about a share of the image drawn from scale."""

        area = uniform(*scale) * self.num_patches
        # as in the official code, a block never spans the whole grid.
        return block_size(area, aspect_ratio, self.grid_size - 1)

    def __call__(self, batch: list) -> tuple:
        """Collate a batch of images and labels and attach masks.

        Args:
            batch: list of (image, label) pairs.

        Returns:
        (images, labels, context_idx, target_idxs).

        Raises:
            RuntimeError: if the target blocks leave fewer than min_keep context tokens.
        """

        images, labels = default_collate(batch)

        # block sizes are shared across the whole batch,
        #   but positions are samples independently for each image, label pair.

        target_height, target_width = self._sample_block_size(self.target_scale, self.target_aspect_ratio)
        context_height, context_width = self._sample_block_size(self.context_scale, (1.0, 1.0))

        context_masks = []
        target_masks: list[list[torch.Tensor]] = [[] for _ in range(self.num_targets)]

        for _ in range(len(images)):
            # 20 is from the I-JEPA implementation. The official collator keeps the targets and lets the
            # context overlap them when no context fits. We redraw the targets, so the context never sees a target.
            for _ in range(20):
                targets = [block(self.grid_size, target_height, target_width) for _ in range(self.num_targets)]
                covered = torch.stack(targets).any(dim=0)

                # remove target patches from the context so model cannot see them.
                # resample up to 20 times if the context block is too small (less than min_keep patches).
                for _ in range(20):
                    context = block(self.grid_size, context_height, context_width) & ~covered
                    if context.sum() >= self.min_keep:
                        break
                else:
                    # Give up on random sampling and jus use everything that is not convered by targets.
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

        context_idx = stack_indices(context_masks)
        target_idxs = [stack_indices(masks) for masks in target_masks]

        return images, labels, context_idx, target_idxs
