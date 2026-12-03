"""Tests for the fixed sin-cos position embeddings (1D, 2D and 3D)."""

import pytest
import torch

from jepa_playground.encoder import get_1d_pos_embed, get_2d_pos_embed, get_3d_pos_embed, get_pos_embed

SIN_1, COS_1 = 0.8414709848078965, 0.5403023058681398
SIN_2, COS_2 = 0.9092974268256817, -0.4161468365471424
SIN_001, COS_001 = 0.009999833334166664, 0.9999500004166653
SIN_002, COS_002 = 0.01999866669333308, 0.9998000066665778


def test_position_zero_is_all_sin_zero_then_all_cos_one() -> None:
    row = get_1d_pos_embed(8, torch.tensor([0]))
    torch.testing.assert_close(row, torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]]))


def test_dimension_four_uses_frequencies_one_and_one_hundredth() -> None:
    row = get_1d_pos_embed(4, torch.tensor([1]))
    torch.testing.assert_close(row, torch.tensor([[SIN_1, SIN_001, COS_1, COS_001]]), rtol=0, atol=1e-6)


def test_every_row_has_squared_norm_half_the_dimension() -> None:
    embedding = get_1d_pos_embed(16, torch.arange(50))
    torch.testing.assert_close(embedding.pow(2).sum(dim=1), torch.full((50,), 8.0), rtol=0, atol=1e-5)


def test_2d_cell_is_row_embedding_then_column_embedding() -> None:
    # grid 3, cell (row 2, col 1) sits at flat index 2 * 3 + 1 = 7; each axis gets 4 numbers.
    embedding = get_2d_pos_embed(8, grid_size=3)
    expected = torch.tensor([SIN_2, SIN_002, COS_2, COS_002, SIN_1, SIN_001, COS_1, COS_001])
    torch.testing.assert_close(embedding[7], expected, rtol=0, atol=1e-6)


def test_2d_every_cell_matches_its_row_and_column_and_all_cells_differ() -> None:
    grid = 3
    embedding = get_2d_pos_embed(8, grid)

    assert embedding.shape == (grid * grid, 8)
    for row in range(grid):
        for col in range(grid):
            expected = torch.cat(
                [get_1d_pos_embed(4, torch.tensor([row])), get_1d_pos_embed(4, torch.tensor([col]))], 1
            )
            torch.testing.assert_close(embedding[row * grid + col], expected[0])
    assert embedding.unique(dim=0).shape[0] == grid * grid


def test_3d_token_is_time_then_row_then_column_embedding() -> None:
    # dimension 12 gives each axis 4 numbers; token (time 1, row 2, col 0) sits at 1 * 9 + 2 * 3 + 0 = 15.
    embedding = get_3d_pos_embed(12, grid_size=3, num_time_steps=2)
    expected = torch.tensor([SIN_1, SIN_001, COS_1, COS_001, SIN_2, SIN_002, COS_2, COS_002, 0.0, 0.0, 1.0, 1.0])

    assert embedding.shape == (2 * 3 * 3, 12)
    torch.testing.assert_close(embedding[15], expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize(("dimension", "axis_dimension"), [(12, 4), (16, 6)])
def test_3d_every_token_matches_its_axes_cut_to_the_dimension(dimension: int, axis_dimension: int) -> None:
    # 16 is not divisible by 6: each axis gets 6 numbers, and the 18 are cut back to 16.
    grid, time_steps = 3, 2
    embedding = get_3d_pos_embed(dimension, grid, time_steps)

    assert embedding.shape == (time_steps * grid * grid, dimension)
    for time in range(time_steps):
        for row in range(grid):
            for col in range(grid):
                axes = [get_1d_pos_embed(axis_dimension, torch.tensor([p]))[0] for p in (time, row, col)]
                expected = torch.cat(axes)[:dimension]
                torch.testing.assert_close(embedding[time * grid * grid + row * grid + col], expected)


def test_one_time_step_routes_to_2d_and_more_route_to_3d() -> None:
    assert torch.equal(get_pos_embed(8, 3, num_time_steps=1), get_2d_pos_embed(8, 3))
    assert torch.equal(get_pos_embed(12, 3, num_time_steps=2), get_3d_pos_embed(12, 3, 2))


@pytest.mark.parametrize(("dimension", "axis_dimension"), [(12, 4), (16, 6)])
def test_3d_with_one_time_step_is_a_constant_time_part_then_a_2d_embedding(dimension: int, axis_dimension: int) -> None:
    # The spatial part is a 2D embedding of width 2 * axis_dimension, cut like the full 3D embedding.
    grid = 3
    embedding = get_3d_pos_embed(dimension, grid, num_time_steps=1)
    half = axis_dimension // 2
    time_zero = torch.cat([torch.zeros(half), torch.ones(half)]).expand(grid * grid, -1)

    torch.testing.assert_close(embedding[:, :axis_dimension], time_zero)
    spatial = get_2d_pos_embed(2 * axis_dimension, grid)[:, : dimension - axis_dimension]
    torch.testing.assert_close(embedding[:, axis_dimension:], spatial)


def test_2d_embedding_dimension_must_be_divisible_by_four() -> None:
    with pytest.raises(ValueError, match="divisible by 4"):
        get_2d_pos_embed(6, 3)
