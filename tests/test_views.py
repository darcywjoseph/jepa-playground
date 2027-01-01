"""The shipped view makers, and ones from outside the package."""

import pathlib
import subprocess
import sys
import types
from typing import Any

import pytest
import torch
import yaml
from torch.utils.data import Dataset, Subset

from jepa_playground import cli, components, training
from jepa_playground.config import load_config
from jepa_playground.data.episodes import Episodes
from jepa_playground.variants.ijepa import train as ijepa_train
from jepa_playground.variants.lejepa import train as lejepa_train
from jepa_playground.variants.vjepa import train as vjepa_train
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
    FAKE_DATA,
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


@pytest.mark.parametrize(
    ("views", "samples", "targets_per_mask"), [(MULTIBLOCK, image_batch(), [4]), (MULTIBLOCK_3D, video_batch(), [1, 1])]
)
def test_a_masking_scheme_keeps_the_labels_and_makes_the_targets_it_is_set_to(
    views: MaskedViews, samples: list, targets_per_mask: list[int]
) -> None:
    batch = views(samples)

    assert batch.labels is not None and torch.equal(batch.labels, torch.arange(BATCH))
    assert [len(targets) for _, targets in batch.masks] == targets_per_mask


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

    def __init__(self, grid_size: int, visible_share: float, num_time_steps: int = 1) -> None:
        self.num_tokens = grid_size**2 * num_time_steps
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


class Pairs(AugmentedViews):
    """Views with noise added, as many as it works out from a setting of its own."""

    def __init__(self, noise: float, num_pairs: int = 1) -> None:
        super().__init__(2 * num_pairs)
        self.noise = noise

    def __call__(self, samples: list) -> Batch:
        batch = super().__call__(samples)
        return batch._replace(inputs=batch.inputs + self.noise * torch.randn_like(batch.inputs))


class Dimmed(WindowViews):
    """Every other window, darkened, of as many frames as it works out from a setting of its own."""

    def __init__(self, num_steps: int, conditioning_columns: tuple[str, ...], light: float = 0.5) -> None:
        super().__init__(num_steps + 1, conditioning_columns)
        self.light = light

    def wrap(self, dataset: Dataset) -> Dataset:
        return Subset(dataset, range(0, len(dataset), 2))  # type: ignore[arg-type]

    def __call__(self, samples: list) -> Batch:
        batch = super().__call__(samples)
        return batch._replace(inputs=(batch.inputs * self.light).to(batch.inputs.dtype))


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


def test_a_mask_in_a_file_of_ones_own_trains_and_is_evaluated_and_benchmarked_from_the_command_line(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["jepa-playground"])
    (tmp_path / "masks.py").write_text(ROWS)
    config_with_views(tmp_path / "mine.yaml", IJEPA_CONFIG, {"type": "masks.Rows", "num_rows": 3})
    data = {"fake_data": True, "batch_size": 64, "num_workers": 1}
    tiny = as_overrides({"model": TINY_IMAGE_MODEL, "data": data})
    overrides = [*tiny, "runtime.device=cpu", "optimization.max_steps=2", "views.num_rows=2"]

    # a process of its own, whose worker has to find the file too. -P keeps the package's own folder off the path, as
    # for the installed command.
    command = [sys.executable, "-P", "-m", "jepa_playground.cli", "train", "mine.yaml", *overrides]
    command += ["run.dir=runs", "run.name=rows", "logging.media_every=1"]
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
    assert done.returncode == 0, done.stdout
    assert len(list((tmp_path / "runs/rows/media/masks").iterdir())) == 2
    drawn = [line.split() for line in (tmp_path / "drawn.txt").read_text().splitlines()]
    # the command itself tries one batch, and its worker draws the rest.
    assert len({process for process, _ in drawn}) == 2 and {num_rows for _, num_rows in drawn} == {"2"}

    # evaluation draws no masks, so its own workers would only take time to start.
    saved = tmp_path / "runs/rows/config.yaml"
    saved.write_text(saved.read_text().replace("num_workers: 1", "num_workers: 0"))
    cli.main(["eval", "runs/rows", "probe=knn", "--device", "cpu"])
    assert (tmp_path / "runs/rows/result-knn.json").is_file()

    overrides.append("data.num_workers=0")
    cli.main(["bench", "mine.yaml", *overrides, "--warmup", "0", "--steps", "1", "--data-batches", "1"])


@pytest.mark.parametrize(
    ("shipped", "tiny", "views", "override", "saved", "steps"),
    [
        # fake Kinetics trains on 33 clips.
        (
            VJEPA_CONFIG,
            {"data": FAKE_DATA, "model": {"num_frames": 4, **TINY_VIDEO_MODEL}},
            {"type": RANDOM_PATCHES, "visible_share": 0.5},
            "views.visible_share=0.25",
            {"visible_share": 0.25},
            8,
        ),
        (
            LEJEPA_CONFIG,
            {"data": {**FAKE_DATA, "batch_size": 128}, "model": TINY_LEJEPA_MODEL},
            {"type": f"{__name__}.Pairs", "noise": 0.1},
            "views.noise=0.3",
            {"noise": 0.3, "num_pairs": 1},
            4,
        ),
        # 3 training episodes of 40 windows.
        (
            LEWM_CONFIG,
            {"data": {**FAKE_DATA, "batch_size": 8, "test_fraction": 0.35}, "model": TINY_LEWM_MODEL},
            {"type": f"{__name__}.Dimmed", "num_steps": 3},
            "views.num_steps=2",
            {"num_steps": 2, "light": 0.5},
            7,
        ),
        (
            AC_CONFIG,
            {
                "encoder_checkpoint": None,
                "data": {"num_episodes": 24, "batch_size": 4, "num_workers": 0},
                "model": TINY_VIDEO_MODEL,
            },
            {"type": f"{__name__}.Dimmed", "num_steps": 3},
            "views.num_steps=2",
            {"num_steps": 2, "light": 0.5},
            3,
        ),
    ],
)
def test_a_view_maker_of_ones_own_trains_and_its_settings_and_defaults_are_saved(
    shipped: str,
    tiny: dict[str, Any],
    views: dict[str, Any],
    override: str,
    saved: dict[str, Any],
    steps: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = config_with_views(tmp_path / "mine.yaml", shipped, views)
    small = as_overrides({**tiny, "runtime": {"device": "cpu"}, "optimization": {"epochs": 1}})

    run_main(monkeypatch, training.main, path, [*small, override, f"run.dir={tmp_path}", "run.name=mine"])

    assert yaml.safe_load((tmp_path / "mine/config.yaml").read_text())["views"] == {"type": views["type"], **saved}
    assert torch.load(tmp_path / "mine/ckpt.pt")["step"] == steps


def refusal(
    path: str,
    overrides: list[str],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> str:
    """Returns the one line that train refuses path with, once it is sure that no run directory was made."""

    with pytest.raises(SystemExit):
        run_main(monkeypatch, training.main, path, [f"run.dir={tmp_path / 'runs'}", *overrides])

    _, error = capsys.readouterr().err.splitlines()
    assert not (tmp_path / "runs").exists()
    return error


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
        (IJEPA_CONFIG, {"visible_share": 0.5}, [], "Unknown config key views.visible_share."),
        (IJEPA_CONFIG, {"type": ".rows.Rows"}, [], "views.type is '.rows.Rows', which starts with a dot. Set it to"),
        (IJEPA_CONFIG, None, ["variant=.my.train"], "variant is '.my.train', which starts with a dot. Set it to one"),
        (IJEPA_CONFIG, {"type": "multiblock_3d", "num_target_blocks": 4}, [], "a list with one number per mask."),
        (VJEPA_CONFIG, {"type": "multiblock"}, [], "'multiblock', which masks images, but this method trains on clips"),
        (IJEPA_CONFIG, {"type": "augmented"}, [], "'augmented', which makes no masks, but this method predicts masked"),
        (LEJEPA_CONFIG, {"type": "multiblock"}, [], "'multiblock', which gives positions, but this method compares"),
        (LEJEPA_CONFIG, {"type": "augmented"}, [], "Missing config key views.num_views."),
        (LEJEPA_CONFIG, {"type": "augmented", "num_views": 2, "num_crops": 6}, [], "Unknown config key views.num_"),
        (LEWM_CONFIG, {"type": "multiblock"}, [], "gives positions, but this method trains on windows of frames with"),
        (LEWM_CONFIG, {"type": "augmented"}, [], "gives whole views of an image, but this method trains on windows"),
        (LEWM_CONFIG, {"type": "windows"}, [], "Missing config key views.num_frames."),
        (AC_CONFIG, {"type": "multiblock"}, ["encoder_checkpoint=null"], "gives positions, but this method trains on"),
        (
            LEWM_CONFIG,
            {"type": "windows", "num_frames": 4, "conditioning_columns": ["state"]},
            [],
            "Unknown config key views.conditioning_columns.",
        ),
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

    assert message in refusal(path, overrides, tmp_path, monkeypatch, capsys)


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
def test_masks_a_model_cannot_train_on_are_refused_before_the_run_directory_is_made(
    masks: Any,
    message: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(Fixed, "masks", masks)
    path = config_with_views(tmp_path / "mine.yaml", IJEPA_CONFIG, {"type": FIXED})

    error = refusal(path, tiny_overrides(tmp_path, "smooth_l1"), tmp_path, monkeypatch, capsys)

    assert f"views.type is {FIXED!r}, which cannot make a batch to train on: " in error and message in error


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


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (view_by_view, "the views of an image must be next to each other, but their labels differ."),
        (
            lambda batch: batch._replace(inputs=batch.inputs[1:]),
            "it has 11 inputs, but must have 12: num_views is 3, for each of 4 images.",
        ),
    ],
    ids=["the first view of every image first", "a view missing"],
)
def test_views_in_the_wrong_order_or_number_are_refused_before_the_run_directory_is_made(
    change: Any,
    message: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(FixedViews, "change", staticmethod(change))
    path = config_with_views(tmp_path / "mine.yaml", LEJEPA_CONFIG, {"type": FIXED_VIEWS, "num_views": 3})
    tiny = {"data": FAKE_DATA, "model": TINY_LEJEPA_MODEL, "optimization": {"max_steps": 1}}
    overrides = as_overrides({**tiny, "runtime": {"device": "cpu"}})

    assert message in refusal(path, overrides, tmp_path, monkeypatch, capsys)


def test_views_without_labels_are_taken(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FixedViews, "change", staticmethod(lambda batch: batch._replace(labels=None)))
    views = {"type": FIXED_VIEWS, "num_views": 3}

    lejepa_train.check(load_config(config_with_views(tmp_path / "mine.yaml", LEJEPA_CONFIG, views)))


class NeedsLabels(Fixed):
    def wrap(self, dataset: Any) -> Dataset:
        return Subset(dataset, dataset.labels)


def test_a_wrap_that_needs_the_real_dataset_is_not_refused(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = config_with_views(tmp_path / "mine.yaml", IJEPA_CONFIG, {"type": f"{__name__}.NeedsLabels"})

    ijepa_train.check(load_config(path))

    [message] = caplog.messages
    assert "so its batches are not checked: " in message and "no attribute 'labels'" in message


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


def test_a_target_may_share_tokens_with_the_context(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config(config_with_views(tmp_path / "mine.yaml", IJEPA_CONFIG, {"type": FIXED}))
    config["data"]["batch_size"] = BATCH
    monkeypatch.setattr(Fixed, "masks", [Mask(CONTEXT, [TARGET - 4, TARGET])])

    ijepa_train.check(config)


def test_the_check_of_the_views_leaves_the_random_numbers_as_they_were() -> None:
    config = load_config("ijepa/cifar10_IJEPA")
    state = torch.get_rng_state()

    ijepa_train.check(config)

    assert torch.equal(torch.get_rng_state(), state)


def test_ijepa_takes_the_3d_blocks_with_a_mask_token_for_each_mask(tmp_path: pathlib.Path) -> None:
    views = {"type": "multiblock_3d", "num_target_blocks": [4, 2, 1], "spatial_scales": [0.1, 0.3, 0.5]}
    path = config_with_views(tmp_path / "mine.yaml", IJEPA_CONFIG, views)

    model = ijepa_train.train(load_config(path, tiny_overrides(tmp_path, "smooth_l1")))

    assert model.get_parameter("predictor.mask_token").size(0) == 3


def test_mask_tokens_start_at_std_0_02_in_ijepa_and_at_zero_in_vjepa() -> None:
    ijepa = ijepa_train.build_model(
        load_config("ijepa/cifar10_IJEPA", ["model.predictor_dimension=3072", "model.predictor_depth=1"])
    )
    vjepa = vjepa_train.build_model(load_config("vjepa/kinetics400_VJEPA"))

    assert ijepa.get_parameter("predictor.mask_token").std().item() == pytest.approx(0.02, rel=0.1)
    assert not vjepa.get_parameter("predictor.mask_token").any()


def test_the_diagnostics_predict_the_first_target_of_every_mask_for_every_input() -> None:
    first, second = Mask(CONTEXT[:1], [TARGET[:1], TARGET[:1] + 8]), Mask(TARGET[:1], [CONTEXT[:1], TARGET[:1] + 16])
    batch = Batch(torch.zeros(1), None, [first, second])
    loader: Any = types.SimpleNamespace(collate_fn=lambda samples: batch)

    masks = training.held_out_masks(loader, torch.zeros(BATCH, 3, 4, 4))

    assert [idx.tolist() for idx in masks] == [idx.tolist() for idx in (CONTEXT, TARGET, TARGET, CONTEXT)]


def test_a_mask_of_ones_own_is_given_the_time_steps_of_a_clip() -> None:
    maker = components.build_views({"type": RANDOM_PATCHES, "visible_share": 0.5}, GRID, TIME_STEPS)

    assert maker.num_tokens == GRID * GRID * TIME_STEPS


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
