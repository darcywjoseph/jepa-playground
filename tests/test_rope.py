"""Tests for rotary position embeddings: 1D `rotate` and 3D `rotate_3d`."""

import pytest
import torch

from jepa_playground.encoder import Attention, VisionTransformer, rotate, rotate_3d

SIN_1, COS_1 = 0.8414709848078965, 0.5403023058681398
SIN_3, COS_3 = 0.1411200080598672, -0.9899924966004454


def scores(q: torch.Tensor, k: torch.Tensor, q_positions: torch.Tensor, k_positions: torch.Tensor) -> torch.Tensor:
    """Attention scores [B, heads, N, N] of q and k after rotating each by its positions."""
    return rotate(q, q_positions) @ rotate(k, k_positions).transpose(-2, -1)


def scores_3d(q: torch.Tensor, k: torch.Tensor, token_idx: torch.Tensor, grid: int) -> torch.Tensor:
    """Attention scores [B, heads, N, N] after 3D-RoPE on both q and k."""
    return rotate_3d(q, token_idx, grid) @ rotate_3d(k, token_idx, grid).transpose(-2, -1)


def test_rotate_preserves_every_token_norm() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 3, 5, 8)
    positions = torch.randint(0, 50, (2, 5))
    torch.testing.assert_close(rotate(x, positions).norm(dim=-1), x.norm(dim=-1), rtol=1e-5, atol=1e-5)


def test_position_zero_is_the_identity() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 3, 5, 8)
    torch.testing.assert_close(rotate(x, torch.zeros(2, 5, dtype=torch.long)), x, rtol=0, atol=0)


@pytest.mark.parametrize(("position", "expected"), [(1, [COS_1, SIN_1]), (3, [COS_3, SIN_3])])
def test_one_pair_with_frequency_one_turns_by_the_position_in_radians(position: int, expected: list[float]) -> None:
    x = torch.tensor([1.0, 0.0]).view(1, 1, 1, 2)
    rotated = rotate(x, torch.tensor([[position]]))
    torch.testing.assert_close(rotated.flatten(), torch.tensor(expected), rtol=0, atol=1e-6)


def test_rotating_by_p_then_q_equals_rotating_by_p_plus_q() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 3, 5, 8)
    p, q = torch.randint(0, 20, (2, 5)), torch.randint(0, 20, (2, 5))
    torch.testing.assert_close(rotate(rotate(x, p), q), rotate(x, p + q), rtol=1e-5, atol=1e-5)


def test_scores_depend_only_on_relative_position() -> None:
    torch.manual_seed(0)
    q, k = torch.randn(2, 3, 5, 16), torch.randn(2, 3, 5, 16)
    positions = torch.randint(0, 20, (2, 5))
    base = scores(q, k, positions, positions)

    torch.testing.assert_close(scores(q, k, positions + 7, positions + 7), base, rtol=1e-4, atol=1e-4)
    assert (scores(q, k, positions, positions + 7) - base).abs().max() > 0.1


def test_the_two_pairs_of_a_four_number_vector_turn_at_different_speeds() -> None:
    # dimension 4 has frequencies 1 and 1/100, so position 3 turns the pairs by 3 and 0.03 radians.
    x = torch.tensor([1.0, 0.0, 1.0, 0.0]).view(1, 1, 1, 4)
    rotated = rotate(x, torch.tensor([[3]])).flatten()
    angles = torch.stack([torch.atan2(rotated[1], rotated[0]), torch.atan2(rotated[3], rotated[2])])
    torch.testing.assert_close(angles, torch.tensor([3.0, 0.03]), rtol=0, atol=1e-6)


def test_rotate_3d_preserves_every_token_norm() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 3, 6, 16)
    token_idx = torch.randint(0, 2 * 9, (2, 6))
    torch.testing.assert_close(rotate_3d(x, token_idx, 3).norm(dim=-1), x.norm(dim=-1), rtol=1e-5, atol=1e-5)


def test_rotate_3d_leaves_token_zero_unchanged() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 2, 1, 12)
    torch.testing.assert_close(rotate_3d(x, torch.tensor([[0]]), 3), x, rtol=0, atol=0)


@pytest.mark.parametrize(("token", "moved_chunk"), [(9, 0), (3, 1), (1, 2)])
def test_rotate_3d_turns_only_the_chunk_of_the_axis_that_moved(token: int, moved_chunk: int) -> None:
    # grid 3, dimension 6: chunks of 2 numbers for time, row and column. Token 9 is (time 1, row 0, col 0),
    # token 3 is (time 0, row 1, col 0), token 1 is (time 0, row 0, col 1); each moved axis sits at 1.
    x = torch.tensor([1.0, 0.0] * 3).view(1, 1, 1, 6)
    expected = [1.0, 0.0] * 3
    expected[2 * moved_chunk : 2 * moved_chunk + 2] = [COS_1, SIN_1]
    rotated = rotate_3d(x, torch.tensor([[token]]), grid_size=3)
    torch.testing.assert_close(rotated.flatten(), torch.tensor(expected), rtol=0, atol=1e-6)


def test_rotate_3d_leaves_the_leftover_numbers_unrotated() -> None:
    # dimension 16: chunk = (16 // 3) // 2 * 2 = 4, so x[..., 12:] is the leftover.
    torch.manual_seed(0)
    x = torch.randn(2, 3, 6, 16)
    rotated = rotate_3d(x, torch.randint(1, 18, (2, 6)), 3)
    torch.testing.assert_close(rotated[..., 12:], x[..., 12:], rtol=0, atol=0)
    assert (rotated[..., :12] - x[..., :12]).abs().max() > 0.1


@pytest.mark.parametrize("shift", [9, 3, 1], ids=["frame", "row", "column"])
def test_rotate_3d_scores_are_unchanged_when_every_token_moves_together(shift: int) -> None:
    # grid 3. Tokens use time, row and column 0 or 1 only, so a row or column shift never wraps.
    torch.manual_seed(0)
    q, k = torch.randn(2, 2, 8, 12), torch.randn(2, 2, 8, 12)
    token_idx = torch.tensor([t * 9 + r * 3 + c for t in (0, 1) for r in (0, 1) for c in (0, 1)]).expand(2, -1)
    base = scores_3d(q, k, token_idx, 3)

    torch.testing.assert_close(scores_3d(q, k, token_idx + shift, 3), base, rtol=1e-4, atol=1e-4)
    rotated_q = rotate_3d(q, token_idx, 3)
    assert (rotated_q @ rotate_3d(k, token_idx + shift, 3).transpose(-2, -1) - base).abs().max() > 0.1


def test_a_rope_encoder_runs_in_bfloat16_and_matches_float32() -> None:
    torch.manual_seed(0)
    vit = VisionTransformer(image_size=8, patch_size=2, embedding_dimension=24, depth=1, num_heads=2, use_rope=True)
    images = torch.randn(2, 3, 8, 8)

    expected = vit(images)
    tokens = vit.to(torch.bfloat16)(images.to(torch.bfloat16))

    assert tokens.dtype == torch.bfloat16
    torch.testing.assert_close(tokens.float(), expected, atol=0.1, rtol=0.05)


def test_rope_attention_without_token_positions_is_refused() -> None:
    attention = Attention(embedding_dimension=12, num_heads=2, rope_grid_size=2)
    with pytest.raises(ValueError, match="token_idx"):
        attention(torch.randn(1, 4, 12))
