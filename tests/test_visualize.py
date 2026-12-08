"""Each image a model's tensors are drawn as, on inputs small enough to check by hand."""

import pytest
import torch

from jepa_playground.eval import visualize

WHITE = torch.ones(1, 3, 4, 4)  # one image of 2 by 2 patches, each 2 pixels wide


def test_mask_overlay_keeps_context_patches_tints_targets_and_dims_the_rest() -> None:
    context = visualize.patch_mask(torch.tensor([[0]]), 4)
    target = visualize.patch_mask(torch.tensor([[3]]), 4)

    image = visualize.mask_overlay(WHITE, context, target)

    assert image.shape == (3, 4, 4)
    assert image[:, 0, 0].tolist() == [1.0, 1.0, 1.0]
    assert image[:, 0, 3].tolist() == [0.25, 0.25, 0.25]
    tinted = torch.lerp(torch.full((3,), 0.25), torch.tensor(visualize.TARGET), 0.6)
    assert image[:, 3, 3].tolist() == pytest.approx(tinted.tolist())


def test_error_overlay_is_brightest_on_the_worst_patch_and_grey_where_nothing_was_predicted() -> None:
    error = torch.tensor([[float("nan"), 1.0, 4.0, float("nan")]])

    image = visualize.error_overlay(WHITE, error)

    assert image[:, 2, 0].tolist() == pytest.approx(list(visualize.ERROR))
    assert image[0, 0, 2] < image[0, 2, 0]
    assert image[:, 0, 0].tolist() == image[:, 3, 3].tolist() == pytest.approx([0.35] * 3)


def test_patch_features_gives_like_tokens_one_colour_and_unlike_tokens_another() -> None:
    left, right = torch.tensor([1.0, 0.0, 0.0, 0.0]), torch.tensor([0.0, 2.0, 0.0, 0.0])
    tokens = torch.stack([left, right, left, right]).unsqueeze(0)  # [1, 4 patches, 4]

    image = visualize.patch_features(WHITE, tokens)

    assert image.shape == (3, 14, 8)  # two tiles of 4, one above the other, in borders of 2
    assert bool((image[:, 2:6, 2:6] == 1).all())
    maps = image[:, 8:12, 2:6]
    assert maps[:, 0, 0].tolist() == maps[:, 3, 0].tolist()
    assert maps[:, 0, 0].tolist() != maps[:, 0, 3].tolist()


def test_projection_puts_two_distant_classes_on_opposite_sides_in_two_colours() -> None:
    generator = torch.Generator().manual_seed(0)
    features = 0.1 * torch.randn(40, 5, generator=generator)
    features[20:, 2] += 10
    labels = torch.arange(40) // 20

    image = visualize.projection(features, labels)

    assert image.shape == (3, visualize.TILE, visualize.TILE)
    drawn = (image != visualize.GROUND).any(dim=0)
    colours = {tuple(colour) for colour in image[:, drawn].T.tolist()}
    assert len(colours) == 2
    first = (image == image[:, drawn][:, 0].view(3, 1, 1)).all(dim=0)
    half = visualize.TILE // 2
    assert first[:, :half].any() != first[:, half:].any()


def test_projection_draws_both_components_on_one_scale_so_a_flat_cloud_stays_flat() -> None:
    features = torch.zeros(50, 3)
    features[:, 0] = torch.linspace(-10, 10, 50)
    features[:, 1] = torch.linspace(-1, 1, 50).flip(0) * (torch.arange(50) % 2 * 2 - 1)

    image = visualize.projection(features, torch.zeros(50, dtype=torch.long))

    drawn = (image != visualize.GROUND).any(dim=0)
    rows, columns = drawn.any(dim=1).nonzero(), drawn.any(dim=0).nonzero()
    assert columns.max() - columns.min() > 0.9 * visualize.TILE
    assert rows.max() - rows.min() < 0.2 * visualize.TILE
    assert abs(int(rows.min() + rows.max()) - visualize.TILE) < 8  # in the middle


def test_spectrum_shows_one_bar_for_rank_one_features_and_a_gap_for_a_dead_dimension() -> None:
    rank_one = torch.outer(torch.arange(1.0, 9.0), torch.tensor([1.0, 2.0, 3.0, 0.0]))

    image = visualize.spectrum(rank_one)

    assert image.shape == (1, visualize.TILE, 2 * visualize.TILE + 2)
    singular, std = image[0, -1, : visualize.TILE], image[0, -1, -visualize.TILE :]
    assert singular[0] == visualize.INK and singular[-1] == visualize.GROUND
    assert std[0] == visualize.INK and std[-1] == visualize.GROUND
    assert image[0, 0, 0] == visualize.GROUND  # the tallest bar stops a pixel under the top
