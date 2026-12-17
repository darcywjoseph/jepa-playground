"""Tests for the I-JEPA multi-block and V-JEPA tube mask collators."""

import pytest
import torch

from jepa_playground.masking.block import MultiBlockMaskCollator
from jepa_playground.masking.tube import TubeMaskCollator

GRID = 8
TIME_STEPS = 4
BATCH = 4
SEEDS = range(20)

BLOCK = MultiBlockMaskCollator(GRID, num_target_blocks=4, target_scale=(0.15, 0.2))
TUBE = TubeMaskCollator(GRID, TIME_STEPS, num_blocks=(4, 2), spatial_scales=(0.15, 0.5))


def image_batch() -> list[tuple[torch.Tensor, int]]:
    return [(torch.zeros(3, 4, 4), label) for label in range(BATCH)]


def video_batch() -> list[tuple[torch.Tensor, int]]:
    return [(torch.zeros(3, TIME_STEPS, 4, 4), label) for label in range(BATCH)]


def context_target_pairs(collator: str, seed: int) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], int]:
    """Returns every (context [B, K], target [B, M]) pair one call produces, and the token count."""
    torch.manual_seed(seed)
    if collator == "block":
        _, _, context, targets = BLOCK(image_batch())
        return [(context, target) for target in targets], GRID * GRID
    _, _, contexts, targets = TUBE(video_batch())
    return list(zip(contexts, targets, strict=True)), GRID * GRID * TIME_STEPS


@pytest.mark.parametrize("collator", ["block", "tube"])
def test_indices_are_long_and_in_range(collator: str) -> None:
    for seed in SEEDS:
        pairs, num_tokens = context_target_pairs(collator, seed)
        for context, target in pairs:
            for idx in (context, target):
                assert idx.dtype == torch.long
                assert idx.min() >= 0
                assert idx.max() < num_tokens


@pytest.mark.parametrize("collator", ["block", "tube"])
def test_no_token_repeats_within_a_row(collator: str) -> None:
    for seed in SEEDS:
        pairs, _ = context_target_pairs(collator, seed)
        for context, target in pairs:
            for idx in (context, target):
                for row in idx:
                    assert row.unique().numel() == row.numel()


@pytest.mark.parametrize("collator", ["block", "tube"])
def test_context_never_contains_a_target_token(collator: str) -> None:
    for seed in SEEDS:
        pairs, _ = context_target_pairs(collator, seed)
        for context, target in pairs:
            for context_row, target_row in zip(context, target, strict=True):
                assert not set(context_row.tolist()) & set(target_row.tolist())


@pytest.mark.parametrize("collator", ["block", "tube"])
def test_same_seed_gives_same_indices(collator: str) -> None:
    first, _ = context_target_pairs(collator, seed=7)
    second, _ = context_target_pairs(collator, seed=7)
    for (context_a, target_a), (context_b, target_b) in zip(first, second, strict=True):
        assert torch.equal(context_a, context_b)
        assert torch.equal(target_a, target_b)


def test_block_context_cut_to_the_batch_minimum_keeps_the_lower_half_as_often_as_the_upper() -> None:
    torch.manual_seed(0)
    _, _, context, _ = BLOCK([(torch.zeros(3, 4, 4), 0)] * 256)

    lower = int((context // GRID >= GRID // 2).sum())
    assert lower > 0.7 * (context.numel() - lower)


def test_tube_masks_cut_to_the_batch_minimum_keep_the_last_time_step_as_often_as_the_first() -> None:
    torch.manual_seed(0)
    collator = TubeMaskCollator(GRID, 8, num_blocks=(8, 2), spatial_scales=(0.15, 0.7))
    _, _, contexts, targets = collator([(torch.zeros(3, 8, 4, 4), 0)] * 32)

    for idx in (*contexts, *targets):
        per_step = (idx // (GRID * GRID)).flatten().bincount(minlength=8)
        assert per_step[-1] > 0.7 * per_step[0]


def test_block_returns_one_target_per_block_and_batched_images() -> None:
    torch.manual_seed(0)
    images, labels, context, targets = BLOCK(image_batch())

    assert images.shape == (BATCH, 3, 4, 4)
    assert torch.equal(labels, torch.arange(BATCH))
    assert context.ndim == 2
    assert context.shape[0] == BATCH
    assert len(targets) == 4
    for target in targets:
        assert target.ndim == 2
        assert target.shape[0] == BATCH


def test_block_context_keeps_min_keep_tokens_when_the_context_block_is_too_small() -> None:
    collator = MultiBlockMaskCollator(
        GRID, num_target_blocks=2, target_scale=(0.1, 0.1), context_scale=(0.1, 0.1), min_keep=20
    )
    for seed in SEEDS:
        torch.manual_seed(seed)
        _, _, context, _ = collator(image_batch())
        assert context.shape[1] >= 20


def test_block_square_target_is_a_contiguous_four_by_four_square() -> None:
    # 0.25 of an 8x8 grid is 16 patches, so a 1.0 aspect ratio gives a 4x4 square.
    collator = MultiBlockMaskCollator(
        GRID, num_target_blocks=2, target_scale=(0.25, 0.25), target_aspect_ratio=(1.0, 1.0)
    )
    for seed in SEEDS:
        torch.manual_seed(seed)
        _, _, _, targets = collator(image_batch())
        for target in targets:
            assert target.shape == (BATCH, 16)
            for row in target:
                rows, cols = row // GRID, row % GRID
                top, left = int(rows.min()), int(cols.min())
                cells = set(zip(rows.tolist(), cols.tolist(), strict=True))
                assert cells == {(r, c) for r in range(top, top + 4) for c in range(left, left + 4)}


def test_tube_returns_one_mask_per_type_and_batched_videos() -> None:
    torch.manual_seed(0)
    videos, labels, contexts, targets = TUBE(video_batch())

    assert videos.shape == (BATCH, 3, TIME_STEPS, 4, 4)
    assert torch.equal(labels, torch.arange(BATCH))
    assert len(contexts) == len(targets) == 2
    for idx in (*contexts, *targets):
        assert idx.ndim == 2
        assert idx.shape[0] == BATCH


def test_tube_context_keeps_min_keep_tokens() -> None:
    # Two 7x7 tubes on an 8x8 grid leave 15, 8 or 1 free cells per frame (60, 32 or 4 tokens over
    # 4 frames), so min_keep 10 forces a resample whenever the two tubes sit diagonally apart.
    collator = TubeMaskCollator(
        GRID, TIME_STEPS, num_blocks=(2,), spatial_scales=(0.7,), aspect_ratio=(1.0, 1.0), min_keep=10
    )
    for seed in SEEDS:
        torch.manual_seed(seed)
        _, _, contexts, _ = collator(video_batch())
        assert contexts[0].shape[1] >= 10


def test_tube_covers_the_same_square_at_every_time_step() -> None:
    # 0.25 of an 8x8 frame is 16 cells, so a 1.0 aspect ratio gives a 4x4 square per frame.
    collator = TubeMaskCollator(GRID, TIME_STEPS, num_blocks=(1,), spatial_scales=(0.25,), aspect_ratio=(1.0, 1.0))
    for seed in SEEDS:
        torch.manual_seed(seed)
        _, _, contexts, targets = collator(video_batch())
        assert targets[0].shape == (BATCH, TIME_STEPS * 16)
        assert contexts[0].shape == (BATCH, TIME_STEPS * (GRID * GRID - 16))
        for row in targets[0]:
            times, cells = row // (GRID * GRID), row % (GRID * GRID)
            cells_per_step = [set(cells[times == t].tolist()) for t in range(TIME_STEPS)]
            assert len(cells_per_step[0]) == 16
            assert all(step == cells_per_step[0] for step in cells_per_step)


def test_tube_needs_one_scale_per_mask_type() -> None:
    with pytest.raises(ValueError, match="one scale per mask type"):
        TubeMaskCollator(GRID, TIME_STEPS, num_blocks=(8, 2), spatial_scales=(0.15,))


def test_tube_covering_the_whole_frame_raises() -> None:
    collator = TubeMaskCollator(GRID, TIME_STEPS, num_blocks=(1,), spatial_scales=(1.0,), aspect_ratio=(1.0, 1.0))
    torch.manual_seed(0)
    with pytest.raises(RuntimeError, match="leave fewer than"):
        collator(video_batch())


def test_a_block_asked_to_cover_the_whole_grid_stops_one_patch_short_of_each_side() -> None:
    collator = MultiBlockMaskCollator(
        GRID, num_target_blocks=1, target_scale=(1.0, 1.0), target_aspect_ratio=(1.0, 1.0), context_scale=(1.0, 1.0)
    )
    torch.manual_seed(0)
    _, _, context, (target,) = collator(image_batch())

    assert target.size(1) == (GRID - 1) ** 2
    assert context.size(1) >= 4


def test_block_targets_leaving_too_little_context_raise() -> None:
    collator = MultiBlockMaskCollator(
        GRID, num_target_blocks=4, target_scale=(1.0, 1.0), target_aspect_ratio=(1.0, 1.0), min_keep=GRID * 2
    )
    torch.manual_seed(0)
    with pytest.raises(RuntimeError, match="context tokens"):
        collator(image_batch())


def test_block_redraws_targets_on_a_small_grid_instead_of_failing() -> None:
    collator = MultiBlockMaskCollator(4)
    batch = [(torch.zeros(3, 2, 2), label) for label in range(BATCH)]
    for seed in range(300):
        torch.manual_seed(seed)
        _, _, context, targets = collator(batch)
        assert context.size(1) >= 4
        for target in targets:
            for context_row, target_row in zip(context, target, strict=True):
                assert not set(context_row.tolist()) & set(target_row.tolist())
