"""3D masking ('tubes') for V-JEPA."""

import torch
from torch.utils.data import default_collate

from jepa_playground.masking.common import block, block_size, stack_indices


class TubeMaskCollator:
    """batch video, label paris with 3D masks."""

    def __init__(
        self,
        grid_size: int,
        num_time_steps: int,
        num_blocks: tuple[int, ...] = (8, 2),
        spatial_scales: tuple[float, ...] = (0.15, 0.7),
        aspect_ratio: tuple[float, float] = (0.75, 1.5),
        min_keep: int = 4,
    ) -> None:

        if len(num_blocks) != len(spatial_scales):
            raise ValueError("one scale per mask type required.")

        self.grid_size = grid_size
        self.num_time_steps = num_time_steps
        self.num_blocks = num_blocks
        self.spatial_scales = spatial_scales
        self.aspect_ratio = aspect_ratio
        self.min_keep = min_keep

    def _sample_mask(self, batch_size: int, num_blocks: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample one mask type on a batch.

        Args:
            batch_size: number of videos.
            num_blocks: how many tubes merged into the target.
            scale: fraction of a frame each tube will covers.

        Returns:
            (context_idx [B, K], target_idx [B, M]) token indices.
        """

        height, width = block_size(scale * self.grid_size**2, self.aspect_ratio, self.grid_size)

        context_masks, target_masks = [], []

        for _ in range(batch_size):
            # resample if the tubes accidently cover whole video
            for _ in range(20):
                target = torch.stack([block(self.grid_size, height, width) for _ in range(num_blocks)]).any(dim=0)
                # a tube is its block on every time step.
                target = target.expand(self.num_time_steps, -1, -1)
                if (~target).sum() >= self.min_keep:
                    break
            else:
                raise RuntimeError(f"tubes of size {height}x{width} leave fewer than {self.min_keep} context tokens")

            context_masks.append(~target.flatten())
            target_masks.append(target.flatten())

        return stack_indices(context_masks), stack_indices(target_masks)

    def __call__(self, batch: list) -> tuple:
        """Collate a batch of videos + labels, attach a mask per mask type.

        Args:
            batch: list of (video, label) pairs, each video [C, T, H, W].

        Returns:
            (videos, labels, context_idxs, target_idxs).
        """

        videos, labels = default_collate(batch)

        context_idxs, target_idxs = [], []

        for num_blocks, scale in zip(self.num_blocks, self.spatial_scales, strict=True):
            context_idx, target_idx = self._sample_mask(len(videos), num_blocks, scale)
            context_idxs.append(context_idx)
            target_idxs.append(target_idx)

        return videos, labels, context_idxs, target_idxs
