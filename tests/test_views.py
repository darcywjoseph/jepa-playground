"""The shipped view makers, and ones from outside the package."""

import pathlib
import re
import subprocess
import sys
import types
from typing import Any

import pytest
import torch
import yaml
from torch.utils.data import Dataset, Subset, default_collate

from jepa_playground import components, training
from jepa_playground.config import OutsideError, load_config
from jepa_playground.data import normalised
from jepa_playground.data.episodes import Episodes
from jepa_playground.variants.ijepa import train as ijepa_train
from jepa_playground.variants.lejepa import train as lejepa_train
from jepa_playground.variants.lewm import train as lewm_train
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa2 import train_ac
from jepa_playground.views import (
    AugmentedViews,
    Batch,
    Mask,
    MaskedViews,
    MultiBlock3DViews,
    MultiBlockViews,
    WindowViews,
)
from tests.conftest import IJEPA_CONFIG, TINY_IMAGE_MODEL, VARIANTS, as_overrides
from tests.test_components import tiny_overrides
from tests.test_train_smoke import (
    AC_CONFIG,
    LEJEPA_CONFIG,
    LEWM_CONFIG,
    TINY_LEJEPA_MODEL,
    TINY_LEWM_MODEL,
    TINY_VIDEO_MODEL,
    VJEPA_CONFIG,
    run_main,
)

GRID = 8
TIME_STEPS = 4
BATCH = 4
SEEDS = range(20)

MULTIBLOCK = MultiBlockViews(GRID, num_target_blocks=4, target_scale=(0.15, 0.2))
MULTIBLOCK_3D = MultiBlock3DViews(GRID, TIME_STEPS, num_target_blocks=(4, 2), spatial_scales=(0.15, 0.5))


def image_batch() -> list[tuple[torch.Tensor, int]]:
    return [(torch.zeros(3, 4, 4), label) for label in range(BATCH)]


def video_batch() -> list[tuple[torch.Tensor, int]]:
    return [(torch.zeros(3, TIME_STEPS, 4, 4), label) for label in range(BATCH)]


def context_target_pairs(name: str, seed: int) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], int]:
    """Returns every (context [B, K], target [B, M]) pair one call produces, and the token count."""
    torch.manual_seed(seed)
    if name == "multiblock":
        masks, num_tokens = MULTIBLOCK(image_batch()).masks, GRID * GRID
    else:
        masks, num_tokens = MULTIBLOCK_3D(video_batch()).masks, GRID * GRID * TIME_STEPS
    return [(context, target) for context, targets in masks for target in targets], num_tokens


@pytest.mark.parametrize("name", ["multiblock", "multiblock_3d"])
def test_indices_are_long_and_in_range(name: str) -> None:
    for seed in SEEDS:
        pairs, num_tokens = context_target_pairs(name, seed)
        for context, target in pairs:
            for idx in (context, target):
                assert idx.dtype == torch.long
                assert idx.min() >= 0
                assert idx.max() < num_tokens


@pytest.mark.parametrize("name", ["multiblock", "multiblock_3d"])
def test_no_token_repeats_within_a_row(name: str) -> None:
    for seed in SEEDS:
        pairs, _ = context_target_pairs(name, seed)
        for context, target in pairs:
            for idx in (context, target):
                for row in idx:
                    assert row.unique().numel() == row.numel()


@pytest.mark.parametrize("name", ["multiblock", "multiblock_3d"])
def test_context_never_contains_a_target_token(name: str) -> None:
    for seed in SEEDS:
        pairs, _ = context_target_pairs(name, seed)
        for context, target in pairs:
            for context_row, target_row in zip(context, target, strict=True):
                assert not set(context_row.tolist()) & set(target_row.tolist())


@pytest.mark.parametrize("name", ["multiblock", "multiblock_3d"])
def test_same_seed_gives_same_indices(name: str) -> None:
    first, _ = context_target_pairs(name, seed=7)
    second, _ = context_target_pairs(name, seed=7)
    for (context_a, target_a), (context_b, target_b) in zip(first, second, strict=True):
        assert torch.equal(context_a, context_b)
        assert torch.equal(target_a, target_b)


def test_multiblock_context_cut_to_the_batch_minimum_keeps_the_lower_half_as_often_as_the_upper() -> None:
    torch.manual_seed(0)
    [(context, _)] = MULTIBLOCK([(torch.zeros(3, 4, 4), 0)] * 256).masks

    lower = int((context // GRID >= GRID // 2).sum())
    assert lower > 0.7 * (context.numel() - lower)


def test_multiblock_3d_masks_cut_to_the_batch_minimum_keep_the_last_time_step_as_often_as_the_first() -> None:
    torch.manual_seed(0)
    views = MultiBlock3DViews(GRID, 8, num_target_blocks=(8, 2), spatial_scales=(0.15, 0.7))
    masks = views([(torch.zeros(3, 8, 4, 4), 0)] * 32).masks

    for idx in (idx for context, targets in masks for idx in (context, *targets)):
        per_step = (idx // (GRID * GRID)).flatten().bincount(minlength=8)
        assert per_step[-1] > 0.7 * per_step[0]


def test_multiblock_returns_one_target_per_block_and_batched_images() -> None:
    torch.manual_seed(0)
    images, labels, [(context, targets)], _ = MULTIBLOCK(image_batch())

    assert images.shape == (BATCH, 3, 4, 4)
    assert labels is not None and torch.equal(labels, torch.arange(BATCH))
    assert context.ndim == 2
    assert context.shape[0] == BATCH
    assert len(targets) == 4
    for target in targets:
        assert target.ndim == 2
        assert target.shape[0] == BATCH


def test_multiblock_context_keeps_min_keep_tokens_when_the_context_block_is_too_small() -> None:
    views = MultiBlockViews(GRID, num_target_blocks=2, target_scale=(0.1, 0.1), context_scale=(0.1, 0.1), min_keep=20)
    for seed in SEEDS:
        torch.manual_seed(seed)
        [(context, _)] = views(image_batch()).masks
        assert context.shape[1] >= 20


def test_multiblock_square_target_is_a_contiguous_four_by_four_square() -> None:
    # 0.25 of an 8x8 grid is 16 patches, so a 1.0 aspect ratio gives a 4x4 square.
    views = MultiBlockViews(GRID, num_target_blocks=2, target_scale=(0.25, 0.25), target_aspect_ratio=(1.0, 1.0))
    for seed in SEEDS:
        torch.manual_seed(seed)
        [(_, targets)] = views(image_batch()).masks
        for target in targets:
            assert target.shape == (BATCH, 16)
            for row in target:
                rows, cols = row // GRID, row % GRID
                top, left = int(rows.min()), int(cols.min())
                cells = set(zip(rows.tolist(), cols.tolist(), strict=True))
                assert cells == {(r, c) for r in range(top, top + 4) for c in range(left, left + 4)}


@pytest.mark.parametrize(
    "views",
    [
        MultiBlockViews(GRID, num_target_blocks=1, target_scale=(0.125, 0.125), target_aspect_ratio=(2.0, 2.0)),
        MultiBlock3DViews(GRID, 1, num_target_blocks=(1,), spatial_scales=(0.125,), target_aspect_ratio=(2.0, 2.0)),
    ],
)
def test_an_aspect_ratio_of_two_gives_target_blocks_twice_as_high_as_wide(views: MaskedViews) -> None:
    torch.manual_seed(0)
    [(_, [target])] = views(image_batch()).masks

    # 0.125 of an 8x8 grid is 8 patches: 4 high and 2 wide.
    for row in target:
        assert (len((row // GRID).unique()), len((row % GRID).unique()), len(row)) == (4, 2, 8)


def test_multiblock_context_covers_the_share_of_the_image_that_context_scale_gives() -> None:
    views = MultiBlockViews(GRID, num_target_blocks=1, target_scale=(1 / 64, 1 / 64), context_scale=(0.25, 0.25))
    torch.manual_seed(0)
    [(context, _)] = views(image_batch()).masks

    # 0.25 of an 8x8 grid is a 4x4 block, less the one patch of the target if that is inside it.
    assert context.size(1) in (15, 16)
    for row in context:
        assert row.max() // GRID - row.min() // GRID == 3


@pytest.mark.parametrize("name", ["multiblock", "multiblock_3d"])
def test_each_input_of_a_batch_has_blocks_at_positions_of_its_own(name: str) -> None:
    for context, target in context_target_pairs(name, seed=0)[0]:
        assert len(context.unique(dim=0)) > 1
        assert len(target.unique(dim=0)) > 1


def test_multiblock_3d_returns_one_mask_per_number_of_blocks_and_batched_videos() -> None:
    torch.manual_seed(0)
    videos, labels, masks, _ = MULTIBLOCK_3D(video_batch())

    assert videos.shape == (BATCH, 3, TIME_STEPS, 4, 4)
    assert labels is not None and torch.equal(labels, torch.arange(BATCH))
    assert [len(targets) for _, targets in masks] == [1, 1]
    for idx in (idx for context, targets in masks for idx in (context, *targets)):
        assert idx.ndim == 2
        assert idx.shape[0] == BATCH


def test_multiblock_3d_context_keeps_min_keep_tokens() -> None:
    # Two 7x7 blocks on an 8x8 grid leave 15, 8 or 1 free cells per frame (60, 32 or 4 tokens over
    # 4 frames), so min_keep 10 forces a resample whenever the two blocks sit diagonally apart.
    views = MultiBlock3DViews(
        GRID, TIME_STEPS, num_target_blocks=(2,), spatial_scales=(0.7,), target_aspect_ratio=(1.0, 1.0), min_keep=10
    )
    for seed in SEEDS:
        torch.manual_seed(seed)
        [(context, _)] = views(video_batch()).masks
        assert context.shape[1] >= 10


def test_multiblock_3d_covers_the_same_square_at_every_time_step() -> None:
    # 0.25 of an 8x8 frame is 16 cells, so a 1.0 aspect ratio gives a 4x4 square per frame.
    views = MultiBlock3DViews(
        GRID, TIME_STEPS, num_target_blocks=(1,), spatial_scales=(0.25,), target_aspect_ratio=(1.0, 1.0)
    )
    for seed in SEEDS:
        torch.manual_seed(seed)
        [(context, [target])] = views(video_batch()).masks
        assert target.shape == (BATCH, TIME_STEPS * 16)
        assert context.shape == (BATCH, TIME_STEPS * (GRID * GRID - 16))
        for row in target:
            times, cells = row // (GRID * GRID), row % (GRID * GRID)
            cells_per_step = [set(cells[times == t].tolist()) for t in range(TIME_STEPS)]
            assert len(cells_per_step[0]) == 16
            assert all(step == cells_per_step[0] for step in cells_per_step)


def test_multiblock_3d_needs_one_scale_per_number_of_blocks() -> None:
    with pytest.raises(ValueError, match="a list with one number per mask"):
        MultiBlock3DViews(GRID, TIME_STEPS, num_target_blocks=(8, 2), spatial_scales=(0.15,))


def test_multiblock_3d_covering_the_whole_frame_raises() -> None:
    views = MultiBlock3DViews(
        GRID, TIME_STEPS, num_target_blocks=(1,), spatial_scales=(1.0,), target_aspect_ratio=(1.0, 1.0)
    )
    torch.manual_seed(0)
    with pytest.raises(RuntimeError, match="leave fewer than"):
        views(video_batch())


def test_a_block_asked_to_cover_the_whole_grid_stops_one_patch_short_of_each_side() -> None:
    views = MultiBlockViews(
        GRID, num_target_blocks=1, target_scale=(1.0, 1.0), target_aspect_ratio=(1.0, 1.0), context_scale=(1.0, 1.0)
    )
    torch.manual_seed(0)
    [(context, [target])] = views(image_batch()).masks

    assert target.size(1) == (GRID - 1) ** 2
    assert context.size(1) >= 4


def test_multiblock_targets_leaving_too_little_context_raise() -> None:
    views = MultiBlockViews(
        GRID, num_target_blocks=4, target_scale=(1.0, 1.0), target_aspect_ratio=(1.0, 1.0), min_keep=GRID * 2
    )
    torch.manual_seed(0)
    with pytest.raises(RuntimeError, match="context tokens"):
        views(image_batch())


def test_multiblock_redraws_targets_on_a_small_grid_instead_of_failing() -> None:
    views = MultiBlockViews(4)
    batch = [(torch.zeros(3, 2, 2), label) for label in range(BATCH)]
    for seed in range(300):
        torch.manual_seed(seed)
        [(context, targets)] = views(batch).masks
        assert context.size(1) >= 4
        for target in targets:
            for context_row, target_row in zip(context, target, strict=True):
                assert not set(context_row.tolist()) & set(target_row.tolist())


def test_windows_give_the_action_and_state_of_each_frame_but_the_last_in_the_order_the_method_names_them() -> None:
    # every number of a row is the row it is of, the state 100 more and the second number of an action half more.
    rows = torch.arange(9.0)
    episode = {
        "pixels": rows.byte().view(-1, 1, 1, 1).expand(-1, 2, 4, 3),
        "action": torch.stack([rows, rows + 0.5], dim=1),
        "state": rows[:, None] + 100,
    }
    episodes = Episodes.from_episodes([episode], num_steps=3, frameskip=2)
    samples = [episodes[1], episodes[4]]  # frames 1, 3, 5 and 4, 6, 8

    batch = WindowViews(num_frames=3, conditioning_columns=("action", "state"))(samples)
    swapped = WindowViews(num_frames=3, conditioning_columns=("state", "action"))(samples)

    assert batch.inputs.dtype == torch.uint8 and batch.inputs.shape == (2, 3, 3, 2, 4)
    assert batch.inputs[:, :, 0, 0, 0].tolist() == [[1, 3, 5], [4, 6, 8]]
    assert batch.labels is None and batch.masks == []
    assert batch.conditioning is not None and swapped.conditioning is not None
    # a frame's action is that of its row and of the row the frameskip leaves out.
    assert batch.conditioning.tolist() == [
        [[1, 1.5, 2, 2.5, 101], [3, 3.5, 4, 4.5, 103]],
        [[4, 4.5, 5, 5.5, 104], [6, 6.5, 7, 7.5, 106]],
    ]
    assert swapped.conditioning[1].tolist() == [[104, 4, 4.5, 5, 5.5], [106, 6, 6.5, 7, 7.5]]


class RandomPatches(MaskedViews):
    """Shows a random share of the patches and predicts the rest."""

    def __init__(self, grid_size: int, visible_share: float) -> None:
        self.num_tokens = grid_size**2
        self.num_visible = round(visible_share * self.num_tokens)

    def sample_masks(self, batch_size: int) -> list[Mask]:
        order = torch.stack([torch.randperm(self.num_tokens) for _ in range(batch_size)])
        return [Mask(order[:, : self.num_visible], [order[:, self.num_visible :]])]


class HalfTheData(RandomPatches):
    def wrap(self, dataset: Dataset) -> Dataset:
        return Subset(dataset, range(len(dataset) // 2))  # type: ignore[arg-type]


class Unmasked(RandomPatches):
    provides = None


class NoMasks(MaskedViews):
    num_masks = 0

    def sample_masks(self, batch_size: int) -> list[Mask]:
        return []


class SaysNoCount:
    """A view maker with neither num_masks nor num_views."""

    provides: str | None = "positions"

    def wrap(self, dataset: Dataset) -> Dataset:
        return dataset


class SaysNoViews(SaysNoCount):
    provides = None
    num_masks = 0


class SaysNoLength(SaysNoCount):
    provides = "conditioning"
    num_masks = 0


RANDOM_PATCHES, HALF_THE_DATA, UNMASKED = (
    f"{__name__}.{part.__name__}" for part in (RandomPatches, HalfTheData, Unmasked)
)


def config_with_views(path: pathlib.Path, shipped: str, views: dict[str, Any]) -> str:
    """Writes a shipped config with another views section and returns its path."""

    config = yaml.safe_load((VARIANTS / shipped).read_text())
    path.write_text(yaml.safe_dump({**config, "views": views}))
    return str(path)


ROWS = '''
import os
import pathlib

import torch

from jepa_playground.views import Mask, MaskedViews


class Rows(MaskedViews):
    """Hides random rows of patches, the same ones at every time step."""

    def __init__(self, grid_size: int, num_rows: int, num_time_steps: int = 1) -> None:
        self.grid = (num_time_steps, grid_size, grid_size)
        self.num_rows = num_rows

    def sample_masks(self, batch_size: int) -> list[Mask]:
        context, target = [], []
        for _ in range(batch_size):
            hidden = torch.zeros(self.grid, dtype=torch.bool)
            hidden[:, torch.randperm(self.grid[1])[: self.num_rows]] = True
            context.append((~hidden).flatten().nonzero().squeeze(1))
            target.append(hidden.flatten().nonzero().squeeze(1))
        with pathlib.Path("drawn.txt").open("a") as file:
            file.write(f"{os.getpid()} {self.num_rows}\\n")
        return [Mask(torch.stack(context), [torch.stack(target)])]
'''


def command(directory: pathlib.Path, *arguments: str) -> tuple[int, str]:
    """Runs jepa-playground in directory as a process of its own and returns its exit status and output."""

    # -P keeps the package's own folder off the path, as for the installed command.
    done = subprocess.run(
        [sys.executable, "-P", "-m", "jepa_playground.cli", *arguments],
        cwd=directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=240,
    )
    return done.returncode, done.stdout


@pytest.mark.parametrize(
    ("shipped", "model", "batch_size"), [(IJEPA_CONFIG, TINY_IMAGE_MODEL, 64), (VJEPA_CONFIG, TINY_VIDEO_MODEL, 4)]
)
def test_a_mask_in_a_file_of_ones_own_trains_and_is_evaluated_and_benchmarked_from_the_command_line(
    shipped: str, model: dict[str, Any], batch_size: int, tmp_path: pathlib.Path
) -> None:
    (tmp_path / "masks.py").write_text(ROWS)
    config_with_views(tmp_path / "mine.yaml", shipped, {"type": "masks.Rows", "num_rows": 3})
    tiny = as_overrides({"model": model, "data": {"fake_data": True, "batch_size": batch_size, "num_workers": 2}})
    overrides = [*tiny, "runtime.device=cpu", "optimization.max_steps=2", "views.num_rows=2"]

    status, output = command(
        tmp_path, "train", "mine.yaml", *overrides, "run.dir=runs", "run.name=rows", "logging.media_every=1"
    )
    assert status == 0, output
    assert len(list((tmp_path / "runs/rows/media/masks").iterdir())) == 2
    drawn = [line.split() for line in (tmp_path / "drawn.txt").read_text().splitlines()]
    # the command itself tries one batch, and each worker draws its own.
    assert len({process for process, _ in drawn}) == 3 and {num_rows for _, num_rows in drawn} == {"2"}

    status, output = command(tmp_path, "eval", "runs/rows", "probe=knn", "--device", "cpu")
    assert status == 0 and (tmp_path / "runs/rows/result-knn.json").is_file(), output

    status, output = command(
        tmp_path, "bench", "mine.yaml", *overrides, "--warmup", "0", "--steps", "1", "--data-batches", "1"
    )
    assert status == 0, output


HALF_NOISY = '''
import os
import pathlib

import torch
from torch.utils.data import Dataset, default_collate

from jepa_playground.views import Batch


class Draws(Dataset):
    def __init__(self, dataset: Dataset, count: int) -> None:
        self.dataset, self.count = dataset, count

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> list:
        return [self.dataset[index] for _ in range(self.count)]


class HalfNoisy:
    """Views of each image as the augmentations draw them, then as many with noise added."""

    provides = None
    num_masks = 0

    def __init__(self, noise: float, num_pairs: int = 1) -> None:
        self.noise = noise
        self.num_views = 2 * num_pairs

    def wrap(self, dataset: Dataset) -> Dataset:
        return Draws(dataset, self.num_views)

    def __call__(self, samples: list) -> Batch:
        images, labels = default_collate([draw for draws in samples for draw in draws])
        noisy = torch.arange(len(images)) % self.num_views >= self.num_views // 2
        images[noisy] += self.noise * torch.randn_like(images[noisy])
        with pathlib.Path("drawn.txt").open("a") as file:
            file.write(f"{os.getpid()} {self.noise} {len(images)}\\n")
        return Batch(images, labels, [])
'''


def test_augmented_views_in_a_file_of_ones_own_train_lejepa_and_are_evaluated_and_benchmarked_from_the_command_line(
    tmp_path: pathlib.Path,
) -> None:
    (tmp_path / "pairs.py").write_text(HALF_NOISY)
    config_with_views(tmp_path / "mine.yaml", LEJEPA_CONFIG, {"type": "pairs.HalfNoisy", "noise": 0.1})
    data = {"fake_data": True, "batch_size": 32, "num_workers": 2}
    tiny = as_overrides({"model": TINY_LEJEPA_MODEL, "data": data, "eval": {"online_probe": True}})
    overrides = [*tiny, "runtime.device=cpu", "optimization.max_steps=2", "views.noise=0.3"]

    status, output = command(tmp_path, "train", "mine.yaml", *overrides, "run.dir=runs", "run.name=pairs")
    assert status == 0, output
    saved = yaml.safe_load((tmp_path / "runs/pairs/config.yaml").read_text())
    assert saved["views"] == {"type": "pairs.HalfNoisy", "noise": 0.3, "num_pairs": 1}
    drawn = [line.split() for line in (tmp_path / "drawn.txt").read_text().splitlines()]
    # the command itself tries one batch, and each worker draws its own.
    assert len({process for process, *_ in drawn}) == 3 and {(*rest,) for _, *rest in drawn} == {("0.3", "64")}

    status, output = command(tmp_path, "eval", "runs/pairs", "probe=knn", "--device", "cpu")
    assert status == 0 and (tmp_path / "runs/pairs/result-knn.json").is_file(), output

    status, output = command(
        tmp_path, "bench", "mine.yaml", *overrides, "--warmup", "0", "--steps", "1", "--data-batches", "1"
    )
    assert status == 0, output


DIMMED = '''
import os
import pathlib

import torch
from torch.utils.data import Dataset, Subset

from jepa_playground.views import Batch


class Dimmed:
    """Windows of frames, each window darkened by a share of its own, with noise added to the actions."""

    provides = "conditioning"
    num_masks = 0

    def __init__(self, num_frames: int, noise: float, conditioning_columns: tuple, darkest: float = 0.5) -> None:
        self.num_frames, self.noise, self.darkest = num_frames, noise, darkest
        [self.column] = conditioning_columns

    def wrap(self, dataset: Dataset) -> Dataset:
        return Subset(dataset, range(0, len(dataset), 2))

    def __call__(self, samples: list) -> Batch:
        frames = torch.stack([window["pixels"] for window in samples]).movedim(-1, 2)
        shares = self.darkest + (1 - self.darkest) * torch.rand(len(frames), 1, 1, 1, 1)
        actions = torch.stack([window[self.column] for window in samples])[:, :-1]
        with pathlib.Path("drawn.txt").open("a") as file:
            file.write(f"{os.getpid()} {self.noise} {self.column} {list(frames.shape)}\\n")
        return Batch((frames * shares).byte(), None, [], actions + self.noise * torch.randn_like(actions))
'''


def test_windows_in_a_file_of_ones_own_train_lewm_and_are_evaluated_and_benchmarked_from_the_command_line(
    tmp_path: pathlib.Path,
) -> None:
    (tmp_path / "dim.py").write_text(DIMMED)
    config_with_views(tmp_path / "mine.yaml", LEWM_CONFIG, {"type": "dim.Dimmed", "num_frames": 4, "noise": 0.1})
    data = {"fake_data": True, "batch_size": 8, "num_workers": 2, "test_fraction": 0.5}
    tiny = as_overrides({"model": TINY_LEWM_MODEL, "data": data})
    overrides = [*tiny, "runtime.device=cpu", "optimization.max_steps=2", "views.noise=0.3", "views.num_frames=3"]

    status, output = command(tmp_path, "train", "mine.yaml", *overrides, "run.dir=runs", "run.name=dimmed")
    assert status == 0, output
    saved = yaml.safe_load((tmp_path / "runs/dimmed/config.yaml").read_text())
    assert saved["views"] == {"type": "dim.Dimmed", "num_frames": 3, "noise": 0.3, "darkest": 0.5}
    # 3 training episodes of 30 windows, of which its wrap keeps half, in batches of 8.
    assert " 5 steps per epoch" in output
    weights = torch.load(tmp_path / "runs/dimmed/ckpt.pt")["model"]
    assert weights["predictor.transformer.pos_embedding"].shape == (1, 2, 16)
    drawn = [line.split(" ", 1) for line in (tmp_path / "drawn.txt").read_text().splitlines()]
    # the command itself tries one batch, and each worker draws its own.
    assert len({process for process, _ in drawn}) == 3
    assert {rest for _, rest in drawn} == {"0.3 action [8, 3, 3, 28, 28]"}

    status, output = command(tmp_path, "eval", "runs/dimmed", "rollout", "windows=4", "--device", "cpu")
    assert status == 0 and (tmp_path / "runs/dimmed/result-rollout.json").is_file(), output

    status, output = command(
        tmp_path, "bench", "mine.yaml", *overrides, "--warmup", "0", "--steps", "1", "--data-batches", "1"
    )
    assert status == 0, output


NOISY = '''
import os
import pathlib

import torch
from torch.utils.data import Dataset, Subset

from jepa_playground.views import Batch


class Noisy:
    """Windows of frames, with noise added to the states."""

    provides = "conditioning"
    num_masks = 0

    def __init__(self, num_frames: int, noise: float, conditioning_columns: tuple) -> None:
        self.num_frames, self.noise, self.columns = num_frames, noise, conditioning_columns

    def wrap(self, dataset: Dataset) -> Dataset:
        return Subset(dataset, range(0, len(dataset), 2))

    def __call__(self, samples: list) -> Batch:
        frames = torch.stack([window["pixels"] for window in samples]).movedim(-1, 2)
        action, state = (torch.stack([window[name] for window in samples])[:, :-1] for name in self.columns)
        with pathlib.Path("drawn.txt").open("a") as file:
            file.write(f"{os.getpid()} {self.noise} {self.columns} {list(frames.shape)}\\n")
        return Batch(frames, None, [], torch.cat([action, state + self.noise * torch.randn_like(state)], dim=-1))
'''


def test_windows_in_a_file_of_ones_own_train_the_action_conditioned_vjepa2_from_the_command_line(
    tmp_path: pathlib.Path,
) -> None:
    (tmp_path / "noisy.py").write_text(NOISY)
    config_with_views(tmp_path / "mine.yaml", AC_CONFIG, {"type": "noisy.Noisy", "num_frames": 4, "noise": 0.1})
    data = {"num_episodes": 24, "batch_size": 4, "num_workers": 2}
    tiny = as_overrides({"encoder_checkpoint": None, "model": TINY_VIDEO_MODEL, "data": data})

    overrides = [*tiny, "runtime.device=cpu", "optimization.epochs=1", "views.noise=0.3", "views.num_frames=3"]

    status, output = command(tmp_path, "train", "mine.yaml", *overrides, "run.dir=runs", "run.name=noisy")

    assert status == 0, output
    # 24 episodes, of which its wrap keeps half, in batches of 4.
    assert torch.load(tmp_path / "runs/noisy/ckpt.pt")["step"] == 3
    drawn = [line.split(" ", 1) for line in (tmp_path / "drawn.txt").read_text().splitlines()]
    # the command itself tries one batch, and each worker draws its own.
    assert len({process for process, _ in drawn}) == 3
    assert {rest for _, rest in drawn} == {"0.3 ('action', 'state') [4, 3, 3, 64, 64]"}


def test_a_config_with_a_mask_of_ones_own_is_still_checked_against_the_shipped_one(tmp_path: pathlib.Path) -> None:
    path = config_with_views(tmp_path / "mine.yaml", IJEPA_CONFIG, {"type": RANDOM_PATCHES, "visible_share": 0.5})
    text = pathlib.Path(path).read_text()
    pathlib.Path(path).write_text(text.replace("warmup_fraction", "warmup_fractoin"))

    with pytest.raises(ValueError, match="Unknown config key optimization.warmup_fractoin"):
        load_config(path)


@pytest.mark.parametrize(
    ("shipped", "views", "overrides", "message"),
    [
        (
            IJEPA_CONFIG,
            None,
            ["views.visible_share=0.5"],
            "Unknown config key views.visible_share. Keys under views: context_scale, min_keep, num_target_blocks, "
            "target_aspect_ratio, target_scale, type. To set one that views.type has a default for, add it to the "
            "config file.",
        ),
        (
            IJEPA_CONFIG,
            None,
            [f"views.type={RANDOM_PATCHES}"],
            "RandomPatches', which does not take views.num_target_blocks, views.target_scale, "
            "views.target_aspect_ratio, views.context_scale, views.min_keep. It takes: visible_share.",
        ),
        (
            IJEPA_CONFIG,
            {"type": RANDOM_PATCHES, "visible_shore": 0.5},
            [],
            "which does not take views.visible_shore. It takes: visible_share.",
        ),
        (IJEPA_CONFIG, {"type": RANDOM_PATCHES}, [], "which needs views.visible_share in the config file."),
        (IJEPA_CONFIG, {"type": RANDOM_PATCHES, "visible_share": 0.5, "grid_size": 9}, [], "take views.grid_size."),
        (IJEPA_CONFIG, {"type": UNMASKED, "visible_share": 0.5}, [], "Unmasked', which makes no masks, but this"),
        (IJEPA_CONFIG, {"type": "multiblock", "min_keep": 4}, [], "Missing config keys views.num_target_blocks, "),
        (
            IJEPA_CONFIG,
            {"type": "rows"},
            [],
            "views.type is 'rows', which is not known. Set it to one of: multiblock, multiblock_3d, augmented, "
            "windows, or to a class of your own, as module.Class from the directory you run in.",
        ),
        (IJEPA_CONFIG, {"type": "no_such_file.Rows"}, [], "there is no module named 'no_such_file'. Set it to one of"),
        (IJEPA_CONFIG, {"type": "tests.test_views.Rows"}, [], "tests.test_views has no class 'Rows'. Set it to one of"),
        (IJEPA_CONFIG, {"type": "pathlib.Path"}, [], "is not a view maker. Make it a subclass of"),
        (IJEPA_CONFIG, {"type": "jepa_playground.views.MaskedViews"}, [], "MaskedViews has no sample_masks, which a"),
        (IJEPA_CONFIG, {"type": f"{__name__}.NoMasks"}, [], "NoMasks', whose num_masks is 0, but this method needs"),
        (IJEPA_CONFIG, {"type": f"{__name__}.SaysNoCount"}, [], "SaysNoCount', a class without num_masks, which it"),
        (LEJEPA_CONFIG, {"type": f"{__name__}.SaysNoViews"}, [], "SaysNoViews', a class without num_views, which it"),
        (IJEPA_CONFIG, {"visible_share": 0.5}, [], "Unknown config key views.visible_share."),
        (IJEPA_CONFIG, {"type": ".rows.Rows"}, [], "views.type is '.rows.Rows', which starts with a dot. Set it to"),
        (IJEPA_CONFIG, None, ["variant=.my.train"], "variant is '.my.train', which starts with a dot. Set it to one"),
        (IJEPA_CONFIG, {"type": "multiblock_3d", "num_target_blocks": 4}, [], "a list with one number per mask."),
        (VJEPA_CONFIG, {"type": "multiblock"}, [], "'multiblock', which masks images, but this method trains on clips"),
        (IJEPA_CONFIG, {"type": "augmented"}, [], "'augmented', which makes no masks, but this method predicts masked"),
        (LEJEPA_CONFIG, {"type": "multiblock"}, [], "'multiblock', which gives positions, but this method compares"),
        (LEJEPA_CONFIG, {"type": "augmented"}, [], "Missing config key views.num_views."),
        (LEJEPA_CONFIG, {"type": "augmented", "num_views": 2, "num_crops": 6}, [], "Unknown config key views.num_"),
        (LEJEPA_CONFIG, {"type": "no_such_file.Views"}, [], "there is no module named 'no_such_file'. Set it to one"),
        (IJEPA_CONFIG, {"type": "windows", "num_frames": 4}, [], "'windows', which makes no masks, but this method"),
        (LEJEPA_CONFIG, {"type": "windows", "num_frames": 4}, [], "'windows', which gives conditioning, but this"),
        (LEWM_CONFIG, {"type": "multiblock"}, [], "gives positions, but this method trains on windows of frames with"),
        (LEWM_CONFIG, {"type": "augmented"}, [], "gives whole views of an image, but this method trains on windows"),
        (LEWM_CONFIG, {"type": "windows"}, [], "Missing config key views.num_frames."),
        *(
            (AC_CONFIG, views, ["encoder_checkpoint=null"], message)
            for views, message in (
                ({"type": "multiblock"}, "gives positions, but this method trains on windows of frames with"),
                ({"type": "windows"}, "Missing config key views.num_frames."),
                ({"type": f"{__name__}.SaysNoLength"}, "SaysNoLength', a class without num_frames, which it"),
                ({"type": f"{__name__}.OnlyActions", "num_frames": 4}, "conditioning has shape [32, 3, 2], but must"),
            )
        ),
        (
            LEWM_CONFIG,
            {"type": "windows", "num_frames": 4, "conditioning_columns": ["state"]},
            [],
            "Unknown config key views.conditioning_columns.",
        ),
        (LEWM_CONFIG, {"type": f"{__name__}.FixedWindows"}, [], "FixedWindows', which needs views.num_frames in the"),
        (LEWM_CONFIG, {"type": f"{__name__}.SaysNoLength"}, [], "SaysNoLength', a class without num_frames, which it"),
        (LEWM_CONFIG, {"type": "no_such_file.Windows"}, [], "there is no module named 'no_such_file'. Set it to one"),
        (LEJEPA_CONFIG, {"type": "pathlib.Path"}, [], "views.MaskedViews, of AugmentedViews for whole views of an"),
    ],
)
def test_views_that_cannot_work_are_refused_in_one_line_before_the_run_directory_is_made(
    shipped: str,
    views: dict[str, Any] | None,
    overrides: list[str],
    message: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = shipped if views is None else config_with_views(tmp_path / "mine.yaml", shipped, views)

    with pytest.raises(SystemExit):
        run_main(monkeypatch, training.main, path, [f"run.dir={tmp_path / 'runs'}", *overrides])

    _, error = capsys.readouterr().err.splitlines()
    assert message in error
    assert not (tmp_path / "runs").exists()


TOKENS = torch.arange(GRID * GRID).expand(BATCH, -1)
CONTEXT, TARGET = TOKENS[:, :16], TOKENS[:, 16:32]


class Fixed(MaskedViews):
    """Returns the masks a test gives it."""

    masks: Any = None

    def __init__(self, grid_size: int) -> None: ...

    def sample_masks(self, batch_size: int) -> list[Mask]:
        masks: list[Mask] = self.masks
        return masks


FIXED = f"{__name__}.{Fixed.__name__}"
WRONG_MASKS = {
    "no list": (Mask(CONTEXT, [TARGET]), "its masks must be a list of views.Mask."),
    "plain tuple": ([(CONTEXT, [TARGET])], "its masks must be a list of views.Mask."),
    "none": ([], "num_masks is 1, but its number of masks is 0."),
    "one too many": ([Mask(CONTEXT, [TARGET])] * 2, "num_masks is 1, but its number of masks is 2."),
    "targets not in a list": ([Mask(CONTEXT, TARGET)], "target_idxs of mask 0 must be a list"),  # type: ignore[arg-type]
    "no targets": ([Mask(CONTEXT, [])], "target_idxs of mask 0 must be a list"),
    "one row for the batch": (
        [Mask(CONTEXT[:1], [TARGET[:1]])],
        "context_idx of mask 0 has shape [1, 16], but must have 4 rows",
    ),
    "one row": ([Mask(CONTEXT[0], [TARGET])], "context_idx of mask 0 has shape [16], but must have 4 rows"),
    "empty context": ([Mask(CONTEXT[:, :0], [TARGET])], "context_idx of mask 0 has shape [4, 0], but must have"),
    "empty target": ([Mask(CONTEXT, [TARGET, TARGET[:, :0]])], "target_idxs[1] of mask 0 has shape [4, 0], but must"),
    "booleans": ([Mask(TOKENS < 9, [TOKENS >= 9])], "of dtype torch.int64, not torch.bool."),
    "ragged": ([Mask(list(CONTEXT), [TARGET])], "of dtype torch.int64, not list."),  # type: ignore[arg-type]
    "targets of two sizes": ([Mask(CONTEXT, [TARGET, TARGET[:, 1:]])], "mask 0 have [16, 15] tokens, but must all"),
    "too high": ([Mask(CONTEXT, [TARGET + 33])], "target_idxs[0] of mask 0 has the index 64, outside 0 to 63"),
    "negative": ([Mask(CONTEXT - 1, [TARGET])], "context_idx of mask 0 has the index -1, outside 0 to 63"),
    "twice": ([Mask(CONTEXT, [TARGET // 2])], "target_idxs[0] of mask 0 has a token twice for one input."),
    "target is the context": ([Mask(CONTEXT, [CONTEXT])], "whose targets are all in its context, so it hides nothing."),
    "one input hides nothing": (
        [Mask(CONTEXT, [torch.cat([TARGET[1:], CONTEXT[:1]])])],
        "whose targets are all in its context, so it hides nothing.",
    ),
}


@pytest.mark.parametrize(("masks", "message"), WRONG_MASKS.values(), ids=WRONG_MASKS)
def test_masks_a_model_cannot_train_on_are_refused_before_the_run_and_in_each_batch(
    masks: Any, message: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Fixed, "masks", masks)
    config = load_config(config_with_views(tmp_path / "mine.yaml", IJEPA_CONFIG, {"type": FIXED}))
    config["data"]["batch_size"] = BATCH

    with pytest.raises(ValueError, match=re.escape(message)) as refused:
        ijepa_train.check(config)
    assert str(refused.value).startswith(f"views.type is {FIXED!r}, which made a batch that cannot be used: ")
    with pytest.raises(ValueError, match=re.escape(str(refused.value))):
        components.build_views(config["views"], GRID)(image_batch())


class FixedViews(AugmentedViews):
    """Returns the batch a test makes of the one it would have returned."""

    change: Any = None

    def __call__(self, samples: list) -> Batch:
        batch: Batch = type(self).change(super().__call__(samples))
        return batch


def view_by_view(batch: Batch) -> Batch:
    """Reorders the three views of each image to the first of every image, then the second, then the third."""

    order = torch.arange(len(batch.inputs)).view(-1, 3).T.flatten()
    assert batch.labels is not None
    return batch._replace(inputs=batch.inputs[order], labels=batch.labels[order])


FIXED_VIEWS = f"{__name__}.{FixedViews.__name__}"
WRONG_VIEWS: dict[str, tuple[Any, str]] = {
    "no batch": (tuple, "it must be a views.Batch, not tuple."),
    "a view missing": (
        lambda batch: batch._replace(inputs=batch.inputs[1:]),
        "its inputs have shape [11, 3, 32, 32], but must be a tensor of 12 views: num_views is 3, for each of 4",
    ),
    "views in a dimension of their own": (
        lambda batch: batch._replace(inputs=batch.inputs.unflatten(0, (BATCH, 3))),
        "its inputs have shape [4, 3, 3, 32, 32], but must be a tensor of 12 views",
    ),
    "a list": (lambda batch: batch._replace(inputs=list(batch.inputs)), "its inputs have type list, but must be a"),
    "a label for each image": (
        lambda batch: batch._replace(labels=batch.labels[::3]),
        "its labels have shape [4], but must be a tensor of 12, one for each view.",
    ),
    "the first view of every image first": (
        view_by_view,
        "the views of an image must be next to each other, but their labels differ.",
    ),
    "masks": (
        lambda batch: batch._replace(masks=[Mask(CONTEXT, [TARGET])]),
        "num_masks is 0, but its number of masks is 1.",
    ),
}


@pytest.mark.parametrize(("change", "message"), WRONG_VIEWS.values(), ids=WRONG_VIEWS)
def test_views_a_model_cannot_train_on_are_refused_before_the_run_and_in_each_batch(
    change: Any, message: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FixedViews, "change", staticmethod(change))
    views = {"type": FIXED_VIEWS, "num_views": 3}
    config = load_config(config_with_views(tmp_path / "mine.yaml", LEJEPA_CONFIG, views))
    config["data"]["batch_size"] = BATCH

    with pytest.raises(ValueError, match=re.escape(message)) as refused:
        lejepa_train.check(config)
    assert str(refused.value).startswith(f"views.type is {FIXED_VIEWS!r}, which made a batch that cannot be used: ")
    maker = components.build_views(views, GRID)
    dataset: Any = maker.wrap([(torch.zeros(3, 32, 32), label) for label in range(BATCH)])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=re.escape(str(refused.value))):
        maker([dataset[index] for index in range(BATCH)])


def test_views_of_another_size_than_the_model_takes_are_refused_before_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        FixedViews, "change", staticmethod(lambda batch: batch._replace(inputs=batch.inputs[..., :16, :16]))
    )
    views = {"type": FIXED_VIEWS, "num_views": 3}

    with pytest.raises(ValueError, match=re.escape("inputs of shape [3, 16, 16], but the model takes [3, 32, 32].")):
        lejepa_train.check(load_config(config_with_views(tmp_path / "mine.yaml", LEJEPA_CONFIG, views)))


def test_views_without_labels_are_taken(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FixedViews, "change", staticmethod(lambda batch: batch._replace(labels=None)))
    views = {"type": FIXED_VIEWS, "num_views": 3}

    lejepa_train.check(load_config(config_with_views(tmp_path / "mine.yaml", LEJEPA_CONFIG, views)))


class FixedWindows(WindowViews):
    """Returns the batch a test makes of the one it would have returned."""

    change: Any = None

    def __call__(self, samples: list) -> Batch:
        batch: Batch = type(self).change(super().__call__(samples))
        return batch


FIXED_WINDOWS = f"{__name__}.{FixedWindows.__name__}"
WRONG_WINDOWS: dict[str, tuple[Any, str]] = {
    "no batch": (tuple, "it must be a views.Batch, not tuple."),
    "a frame too few": (
        lambda batch: batch._replace(inputs=batch.inputs[:, 1:], conditioning=batch.conditioning[:, 1:]),
        "its inputs have shape [4, 2, 3, 28, 28], but must be a tensor [4, 3, 3, H, W]: num_frames is 3, for each of 4",
    ),
    "a frame too many": (
        lambda batch: batch._replace(inputs=batch.inputs[:, [0, 1, 2, 2]]),
        "its inputs have shape [4, 4, 3, 28, 28], but must be a tensor [4, 3, 3, H, W]",
    ),
    "a window missing": (
        lambda batch: batch._replace(inputs=batch.inputs[1:], conditioning=batch.conditioning[1:]),
        "its inputs have shape [3, 3, 3, 28, 28], but must be a tensor [4, 3, 3, H, W]",
    ),
    "colours last": (
        lambda batch: batch._replace(inputs=batch.inputs.movedim(2, -1)),
        "its inputs have shape [4, 3, 28, 28, 3], but must be a tensor [4, 3, 3, H, W]",
    ),
    "frames in one dimension": (
        lambda batch: batch._replace(inputs=batch.inputs.flatten(0, 1)),
        "its inputs have shape [12, 3, 28, 28], but must be a tensor [4, 3, 3, H, W]",
    ),
    "a list": (lambda batch: batch._replace(inputs=list(batch.inputs)), "its inputs have type list, but must be a"),
    "frames in double precision": (
        lambda batch: batch._replace(inputs=batch.inputs.double()),
        "its inputs are torch.float64, but must be torch.uint8, or torch.float32 if normalised.",
    ),
    "an action for the last frame": (
        lambda batch: batch._replace(conditioning=batch.conditioning[:, [0, 1, 1]]),
        "its conditioning has shape [4, 3, 10], but must be a tensor [4, 2, 10]: for each window, a row of 10 numbers",
    ),
    "an action missing": (
        lambda batch: batch._replace(conditioning=batch.conditioning[:, 1:]),
        "its conditioning has shape [4, 1, 10], but must be a tensor [4, 2, 10]",
    ),
    "the actions of a window missing": (
        lambda batch: batch._replace(conditioning=batch.conditioning[1:]),
        "its conditioning has shape [3, 2, 10], but must be a tensor [4, 2, 10]",
    ),
    "one number of an action": (
        lambda batch: batch._replace(conditioning=batch.conditioning[..., :1]),
        "its conditioning has shape [4, 2, 1], but must be a tensor [4, 2, 10]",
    ),
    "no actions": (lambda batch: batch._replace(conditioning=None), "its conditioning has type NoneType, but must be"),
    "actions in whole numbers": (
        lambda batch: batch._replace(conditioning=batch.conditioning.long()),
        "its conditioning is torch.int64, but must be torch.float32.",
    ),
    "actions in double precision": (
        lambda batch: batch._replace(conditioning=batch.conditioning.double()),
        "its conditioning is torch.float64, but must be torch.float32.",
    ),
    "masks": (
        lambda batch: batch._replace(masks=[Mask(CONTEXT, [TARGET])]),
        "num_masks is 0, but its number of masks is 1.",
    ),
}


def windows_config(tmp_path: pathlib.Path) -> dict[str, Any]:
    """A tiny LeWM config with `FixedWindows` of 3 frames, in batches of BATCH."""

    path = config_with_views(tmp_path / "mine.yaml", LEWM_CONFIG, {"type": FIXED_WINDOWS, "num_frames": 3})
    data = {"fake_data": True, "batch_size": BATCH, "num_workers": 0}
    return load_config(path, as_overrides({"model": TINY_LEWM_MODEL, "data": data}))


@pytest.mark.parametrize(("change", "message"), WRONG_WINDOWS.values(), ids=WRONG_WINDOWS)
def test_windows_a_model_cannot_train_on_are_refused_before_the_run_and_in_each_batch(
    change: Any, message: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FixedWindows, "change", staticmethod(change))
    config = windows_config(tmp_path)

    with pytest.raises(ValueError, match=re.escape(message)) as refused:
        lewm_train.check(config)
    assert str(refused.value).startswith(f"views.type is {FIXED_WINDOWS!r}, which made a batch that cannot be used: ")
    loader = lewm_train.build(config, torch.device("cpu"))[2]
    with pytest.raises(ValueError, match=re.escape(str(refused.value))):
        next(iter(loader))


def test_windows_of_frames_of_another_size_than_the_model_takes_are_refused_before_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        FixedWindows, "change", staticmethod(lambda batch: batch._replace(inputs=batch.inputs[..., :14, :14]))
    )

    message = "inputs of shape [3, 3, 14, 14], but the model takes [3, 3, 28, 28]."
    with pytest.raises(ValueError, match=re.escape(message)):
        lewm_train.check(windows_config(tmp_path))


def test_windows_may_be_normalised_already(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        FixedWindows, "change", staticmethod(lambda batch: batch._replace(inputs=normalised(batch.inputs)))
    )
    config = windows_config(tmp_path)

    lewm_train.check(config)
    model, _, loader = lewm_train.build(config, torch.device("cpu"))
    batch = next(iter(loader))

    assert batch.inputs.dtype == torch.float32 and lewm_train.training_step(model, batch, 0)["loss"].isfinite()


class OnlyActions(WindowViews):
    def __call__(self, samples: list) -> Batch:
        batch = super().__call__(samples)
        assert batch.conditioning is not None
        return batch._replace(conditioning=batch.conditioning[..., :2])


class BatchesItself(Fixed):
    def __call__(self, samples: list) -> Batch:
        inputs, labels = default_collate(samples)
        return Batch(inputs, labels, self.masks)


class CallsTheBase(Fixed):
    def __call__(self, samples: list) -> Batch:
        return super().__call__(samples)


class OnItsOwn:
    """A view maker that is no `MaskedViews`."""

    provides = "positions"
    num_masks = 1
    masks: Any = None

    def wrap(self, dataset: Dataset) -> Dataset:
        return dataset

    def __call__(self, samples: list) -> Batch:
        inputs, labels = default_collate(samples)
        return Batch(inputs, labels, self.masks)


@pytest.mark.parametrize("maker", [BatchesItself, CallsTheBase, OnItsOwn])
@pytest.mark.parametrize("wrong", ["one row for the batch", "twice", "target is the context", "too high"])
def test_wrong_masks_are_refused_whatever_class_batches_them(
    maker: Any, wrong: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    masks, message = WRONG_MASKS[wrong]
    monkeypatch.setattr(maker, "masks", masks)
    views = {"type": f"{__name__}.{maker.__name__}"}
    config = load_config(config_with_views(tmp_path / "mine.yaml", IJEPA_CONFIG, views))
    config["data"]["batch_size"] = BATCH

    with pytest.raises(ValueError, match=re.escape(message)):
        ijepa_train.check(config)
    with pytest.raises(ValueError, match=re.escape(message)):
        components.build_views(views, GRID)(image_batch())


class NoBatch(Fixed):
    def __call__(self, samples: list) -> Any:
        return default_collate(samples)


def test_a_view_maker_must_return_a_batch() -> None:
    with pytest.raises(ValueError, match="NoBatch', which made a batch that cannot be used: it must be a views.Batch"):
        components.build_views({"type": f"{__name__}.NoBatch"}, GRID)(image_batch())


class NeedsLabels(Fixed):
    def wrap(self, dataset: Any) -> Dataset:
        return Subset(dataset, dataset.labels)


class WindowsNeedLabels(WindowViews):
    def wrap(self, dataset: Any) -> Dataset:
        return Subset(dataset, dataset.labels)


def test_a_wrap_that_needs_the_real_dataset_is_not_refused(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = config_with_views(tmp_path / "mine.yaml", IJEPA_CONFIG, {"type": f"{__name__}.NeedsLabels"})

    ijepa_train.check(load_config(path))

    [message] = caplog.messages
    assert "so no batch was tried before the run: " in message and "no attribute 'labels'" in message


def test_the_check_wraps_the_real_windows_of_the_action_conditioned_vjepa2(tmp_path: pathlib.Path) -> None:
    views = {"type": f"{__name__}.WindowsNeedLabels", "num_frames": 4}
    config = load_config(config_with_views(tmp_path / "mine.yaml", AC_CONFIG, views), ["encoder_checkpoint=null"])

    with pytest.raises(OutsideError, match="'Trajectories' object has no attribute 'labels'"):
        train_ac.check(config)


BUGS = {
    "at import": "raise RuntimeError('a bug')",
    "in the constructor": """
class Mine(MaskedViews):
    def __init__(self, grid_size):
        raise ValueError('a bug')""",
    "in sample_masks": """
class Mine(MaskedViews):
    def sample_masks(self, batch_size):
        torch.zeros(3, 4) + torch.zeros(3, 5)  # a bug""",
    "in a library it calls": """
class Mine(MaskedViews):
    def __call__(self, samples):
        torch.utils.data.default_collate([torch.zeros(1), torch.zeros(2)])  # a bug""",
}


def assert_raised_with_its_line(
    file: pathlib.Path, code: str, path: str, overrides: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Writes code to file, trains path with overrides and checks that its error names the line with "a bug"."""

    text = f"import torch\nfrom jepa_playground.views import MaskedViews\n{code}\n"
    file.write_text(text)
    runs = file.parent / "runs"

    with pytest.raises(OutsideError) as raised:
        run_main(monkeypatch, training.main, path, [f"run.dir={runs}", *overrides])

    [line] = [number for number, line in enumerate(text.splitlines(), 1) if "a bug" in line]
    assert f"{file}:{line}: " in str(raised.value)
    assert not runs.exists()


@pytest.mark.parametrize("code", BUGS.values(), ids=BUGS)
def test_a_bug_in_a_view_maker_of_ones_own_is_raised_with_its_file_and_line(
    code: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "buggy", raising=False)
    path = config_with_views(tmp_path / "mine.yaml", IJEPA_CONFIG, {"type": "buggy.Mine"})

    assert_raised_with_its_line(tmp_path / "buggy.py", code, path, [], monkeypatch)


def test_a_bug_in_a_method_of_ones_own_is_raised_with_its_file_and_line_when_it_is_imported(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(tmp_path)
    (tmp_path / "buggy_method").mkdir()

    assert_raised_with_its_line(
        tmp_path / "buggy_method/train.py",
        BUGS["at import"],
        IJEPA_CONFIG,
        ["variant=buggy_method.train"],
        monkeypatch,
    )


class WithDefaults(RandomPatches):
    def __init__(self, grid_size: int, visible_share: float = 0.5, unused: Any = (1, 2)) -> None:
        super().__init__(grid_size, visible_share)


WITH_DEFAULTS = f"{__name__}.{WithDefaults.__name__}"


def test_a_run_records_the_defaults_of_its_view_maker_and_does_not_resume_with_others(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = config_with_views(tmp_path / "mine.yaml", IJEPA_CONFIG, {"type": WITH_DEFAULTS})
    overrides = [*tiny_overrides(tmp_path, "smooth_l1"), "run.name=defaults"]
    run_main(monkeypatch, training.main, path, overrides)

    saved = yaml.safe_load((tmp_path / "runs/defaults/config.yaml").read_text())
    assert saved["views"] == {"type": WITH_DEFAULTS, "visible_share": 0.5, "unused": [1, 2]}

    overrides.append("run.resume=true")
    assert training.read_config(path, overrides)["views"] == saved["views"]
    monkeypatch.setattr(WithDefaults.__init__, "__defaults__", (0.25, (1, 2)))
    with pytest.raises(ValueError, match="needs the config .* started with, but views.visible_share differs from it."):
        training.read_config(path, overrides)


def test_a_default_that_a_config_file_cannot_hold_is_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(WithDefaults.__init__, "__defaults__", (0.5, torch.float32))
    path = config_with_views(tmp_path / "mine.yaml", IJEPA_CONFIG, {"type": WITH_DEFAULTS})

    with pytest.raises(ValueError, match="whose default for unused is torch.float32, which a config file cannot hold"):
        training.read_config(path, ["runtime.device=cpu"])


def test_a_target_may_share_tokens_with_the_context_and_the_check_says_how_many(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    config = load_config(config_with_views(tmp_path / "mine.yaml", IJEPA_CONFIG, {"type": FIXED}))
    config["data"]["batch_size"] = BATCH

    monkeypatch.setattr(Fixed, "masks", [Mask(CONTEXT, [TARGET, TARGET + 8])])  # targets may overlap each other
    ijepa_train.check(config)
    assert not caplog.messages

    monkeypatch.setattr(Fixed, "masks", [Mask(CONTEXT, [TARGET - 4])])
    ijepa_train.check(config)
    assert caplog.messages == [
        f"views.type is {FIXED!r}, whose context shows 25.0% of the tokens to predict in the one batch tried before "
        "the run. Later batches are not checked for this."
    ]


@pytest.mark.parametrize(
    ("train", "shipped"),
    [
        (ijepa_train, "ijepa/cifar10_IJEPA"),
        (vjepa_train, "vjepa/kinetics400_VJEPA"),
        (lejepa_train, "lejepa/cifar10_LeJEPA"),
        (lewm_train, "lewm/pusht_LeWM"),
        (train_ac, "vjepa2/toy_VJEPA2_AC"),
    ],
)
def test_the_check_of_the_views_leaves_the_random_numbers_as_they_were(train: Any, shipped: str) -> None:
    config = load_config(shipped)
    config["data"]["fake_data"] = True
    state = torch.get_rng_state()

    train.check(config)

    assert torch.equal(torch.get_rng_state(), state)


def test_ijepa_takes_the_3d_blocks_with_a_mask_token_for_each_mask(tmp_path: pathlib.Path) -> None:
    views = {"type": "multiblock_3d", "num_target_blocks": [4, 2, 1], "spatial_scales": [0.1, 0.3, 0.5]}
    path = config_with_views(tmp_path / "mine.yaml", IJEPA_CONFIG, views)

    model = ijepa_train.train(load_config(path, tiny_overrides(tmp_path, "smooth_l1")))

    assert model.get_parameter("predictor.mask_token").size(0) == 3


def test_mask_tokens_start_at_std_0_02_in_ijepa_and_at_zero_in_vjepa() -> None:
    ijepa = ijepa_train.build_model(load_config("ijepa/cifar10_IJEPA", ["model.predictor_dimension=3072"]))
    vjepa = vjepa_train.build_model(load_config("vjepa/kinetics400_VJEPA"))

    assert ijepa.get_parameter("predictor.mask_token").std().item() == pytest.approx(0.02, rel=0.1)
    assert not vjepa.get_parameter("predictor.mask_token").any()


def test_the_diagnostics_predict_the_first_target_of_every_mask_for_every_input() -> None:
    first, second = Mask(CONTEXT[:1], [TARGET[:1], TARGET[:1] + 8]), Mask(TARGET[:1], [CONTEXT[:1], TARGET[:1] + 16])
    batch = Batch(torch.zeros(1), None, [first, second])
    loader: Any = types.SimpleNamespace(collate_fn=lambda samples: batch)

    masks = training.held_out_masks(loader, torch.zeros(BATCH, 3, 4, 4))

    assert [idx.tolist() for idx in masks] == [idx.tolist() for idx in (CONTEXT, TARGET, TARGET, CONTEXT)]


@pytest.mark.parametrize(("shipped", "train"), [(IJEPA_CONFIG, ijepa_train), (VJEPA_CONFIG, vjepa_train)])
def test_a_view_maker_may_wrap_the_dataset_it_is_given_samples_of(
    shipped: str, train: Any, tmp_path: pathlib.Path
) -> None:
    sizes = []
    for name in (RANDOM_PATCHES, HALF_THE_DATA):
        path = config_with_views(tmp_path / "mine.yaml", shipped, {"type": name, "visible_share": 0.5})
        config = load_config(path, ["data.fake_data=true"])
        sizes.append(len(train.build(config, torch.device("cpu"))[2].dataset))

    assert sizes[0] // 2 == sizes[1] > 0
