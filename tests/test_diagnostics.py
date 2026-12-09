"""Per-dimension spread and effective rank of [N, D] features."""

import math

import pytest
import torch
from torch import nn

from jepa_playground.eval.diagnostics import effective_rank, embedding_diagnostics, feature_std


def equal_singular_values(rank: int, rows: int = 12, columns: int = 8) -> torch.Tensor:
    """Returns a [rows, columns] matrix of the given rank whose nonzero singular values are all 3."""

    generator = torch.Generator().manual_seed(rank)
    left = torch.linalg.qr(torch.randn(rows, rank, generator=generator, dtype=torch.float64)).Q
    right = torch.linalg.qr(torch.randn(columns, rank, generator=generator, dtype=torch.float64)).Q
    return 3 * left @ right.T


@pytest.mark.parametrize("rank", [1, 2, 5, 8])
def test_effective_rank_of_a_rank_k_matrix_with_equal_singular_values_is_k(rank: int) -> None:
    assert effective_rank(equal_singular_values(rank)) == pytest.approx(rank, abs=1e-6)


def test_effective_rank_of_identical_rows_is_one() -> None:
    assert effective_rank(torch.randn(1, 6).repeat(10, 1)) == pytest.approx(1.0, abs=1e-6)


def test_effective_rank_of_an_all_zero_matrix_is_zero_not_nan() -> None:
    assert effective_rank(torch.zeros(10, 6)) == 0.0


def test_effective_rank_is_the_same_for_float32_and_float64_inputs() -> None:
    features = torch.randn(32, 6, dtype=torch.float64) * torch.tensor(
        [5.0, 3.0, 2.0, 1.0, 0.5, 0.1], dtype=torch.float64
    )

    assert effective_rank(features.float()) == pytest.approx(effective_rank(features), rel=1e-5)


def test_feature_std_returns_the_mean_and_minimum_of_the_per_dimension_spread() -> None:
    features = torch.tensor([[0.0, 1.0, 5.0], [2.0, 1.0, 5.0], [4.0, 1.0, 11.0]])  # stds 2, 0, sqrt(12)

    mean, minimum = feature_std(features)

    assert mean == pytest.approx((2 + 0 + math.sqrt(12)) / 3)
    assert minimum == 0.0


def test_embedding_diagnostics_run_the_encoder_in_eval_mode_and_give_it_back_in_its_mode() -> None:
    inputs = torch.randn(8, 5, 4, generator=torch.Generator().manual_seed(0))
    encoder = nn.Dropout(0.5).train()

    assert embedding_diagnostics(encoder, inputs) == embedding_diagnostics(nn.Identity(), inputs)
    assert encoder.training
