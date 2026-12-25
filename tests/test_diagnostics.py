"""Per-dimension spread and effective rank of [N, D] features, and the collapse metrics of a model."""

import math
import pathlib
import statistics

import numpy as np
import pytest
import torch
from torch import nn

from jepa_playground import training
from jepa_playground.eval import visualize
from jepa_playground.eval.diagnostics import collapse_metrics, effective_rank, feature_std


def equal_singular_values(rank: int, rows: int = 12, columns: int = 8) -> torch.Tensor:
    """Returns a [rows, columns] matrix of the given rank whose nonzero singular values are all 3."""

    generator = torch.Generator().manual_seed(rank)
    left = torch.linalg.qr(torch.randn(rows, rank, generator=generator, dtype=torch.float64)).Q
    right = torch.linalg.qr(torch.randn(columns, rank, generator=generator, dtype=torch.float64)).Q
    return 3 * left @ right.T


@pytest.mark.parametrize("rank", [1, 2, 5, 8])
def test_effective_rank_of_a_rank_k_matrix_with_equal_singular_values_is_k(rank: int) -> None:
    assert effective_rank(equal_singular_values(rank)) == pytest.approx(rank, abs=1e-4)


def test_effective_rank_of_identical_rows_is_one() -> None:
    assert effective_rank(torch.randn(1, 6).repeat(10, 1)) == pytest.approx(1.0, abs=1e-5)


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


def test_effective_rank_of_features_that_are_not_finite_is_nan() -> None:
    assert math.isnan(effective_rank(torch.tensor([[1.0, 2.0], [math.nan, 0.0]])))


class Encodes(nn.Module):
    """A model whose only representation is its inputs, through layer."""

    def __init__(self, layer: nn.Module | None = None) -> None:
        super().__init__()
        self.layer = layer or nn.Identity()

    def representations(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"": self.layer(inputs)}


def measure(model: Encodes, inputs: torch.Tensor, batch_size: int = 1000) -> dict[str, float]:
    return collapse_metrics(model, [inputs], batch_size, torch.device("cpu"))


def basis(size: int) -> torch.Tensor:
    """Returns size orthonormal rows that are not along the axes."""

    return torch.linalg.qr(torch.randn(size, size, generator=torch.Generator().manual_seed(0))).Q


def naive_rankme(rows: list[list[float]]) -> float:
    """RankMe as its paper writes it."""

    singular = np.linalg.svd(np.array(rows), compute_uv=False)
    shares = [value / sum(singular) + 1e-7 for value in singular]
    return math.exp(-sum(share * math.log(share) for share in shares))


@pytest.mark.parametrize("rows", [600, 6000], ids=["singular values", "eigenvalues"])
def test_rankme_adds_the_papers_epsilon_to_each_share(rows: int) -> None:
    features = torch.randn(rows, 1, generator=torch.Generator().manual_seed(0)) @ torch.ones(1, 512)

    expected = math.exp(-(1 + 1e-7) * math.log(1 + 1e-7) - 511 * 1e-7 * math.log(1e-7))  # 1.0008

    assert effective_rank(features) == pytest.approx(expected, rel=2e-5)


def test_the_collapse_metrics_do_not_depend_on_how_many_inputs_are_encoded_at_once() -> None:
    inputs = torch.randn(30, 7, 6, generator=torch.Generator().manual_seed(1))

    assert measure(Encodes(), inputs, batch_size=8) == measure(Encodes(), inputs)


def test_a_batch_of_identical_embeddings_has_rank_one_and_no_spread() -> None:
    metrics = measure(Encodes(), torch.randn(1, 1, 8).expand(200, 4, 8))

    assert metrics["rankme"] == pytest.approx(1, abs=1e-4)
    assert metrics["token_rankme"] == pytest.approx(1, abs=1e-4)
    assert metrics["feature_std"] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("k", [1, 3, 8])
def test_embeddings_spread_equally_over_k_orthogonal_directions_have_rankme_k(k: int) -> None:
    directions = 3 * torch.eye(8)[:k]
    inputs = torch.cat([directions, -directions]).unsqueeze(1)  # each direction holds +3 and -3, the rest 0
    std = math.sqrt(2 * 3**2 / (2 * k - 1))

    metrics = measure(Encodes(), inputs)
    rotated = measure(Encodes(), inputs @ basis(8))

    assert metrics["feature_std"] == pytest.approx(k * std / 8)
    assert metrics["feature_std_min"] == pytest.approx(std if k == 8 else 0)
    for found in (metrics, rotated):
        assert found["rankme"] == pytest.approx(k, abs=1e-4)
        assert found["token_rankme"] == pytest.approx(k, abs=1e-4)


@pytest.mark.parametrize("shape", [(30, 7, 6), (30, 1, 6), (9, 1, 5, 6)], ids=["tokens", "steps", "steps of tokens"])
def test_the_collapse_metrics_match_a_naive_reference_for_every_shape_encode_gives(shape: tuple[int, ...]) -> None:
    scales = torch.tensor([4.0, 2.0, 1.0, 0.5, 0.1, 0.01])
    inputs = torch.randn(shape, generator=torch.Generator().manual_seed(1)) * scales + 0.3
    batch = inputs.double().flatten(1, -2).tolist()
    pooled = [[sum(column) / len(column) for column in zip(*tokens, strict=True)] for tokens in batch]
    stds = [statistics.stdev(column) for column in zip(*pooled, strict=True)]

    metrics = measure(Encodes(), inputs)

    assert metrics == pytest.approx(
        {
            "feature_std": sum(stds) / len(stds),
            "feature_std_min": min(stds),
            "rankme": naive_rankme(pooled),
            "token_rankme": naive_rankme([token for tokens in batch for token in tokens]),
        },
        rel=1e-4,
    )


def test_token_rankme_shows_a_collapse_that_pooling_cancels() -> None:
    varied = basis(8).unsqueeze(1).expand(8, 2, 8)
    along_one = torch.tensor([[1e4], [-1e4]]) * basis(8)[0]  # the same for every input, and 0 on average

    metrics = measure(Encodes(), varied + along_one)

    assert metrics["rankme"] == pytest.approx(8, abs=0.01)
    assert metrics["token_rankme"] < 1.1


def test_rankme_shows_a_collapse_across_inputs_that_the_tokens_of_each_input_hide() -> None:
    by_position = basis(8).expand(16, 8, 8)  # token n is the same in every input

    metrics = measure(Encodes(), by_position)

    assert metrics["feature_std"] == pytest.approx(0, abs=1e-6)
    assert metrics["rankme"] == pytest.approx(1, abs=1e-4)
    assert metrics["token_rankme"] == pytest.approx(8, abs=1e-4)


def test_the_collapse_metrics_encode_in_eval_mode_and_give_the_model_back_in_its_mode() -> None:
    inputs = torch.randn(8, 5, 4, generator=torch.Generator().manual_seed(0))
    model = Encodes(nn.Dropout(0.5)).train()

    assert measure(model, inputs) == measure(Encodes(), inputs)
    assert model.training and model.layer.training


def test_the_features_kept_of_each_representation_are_the_means_of_its_tokens() -> None:
    class EncodesTwice(Encodes):
        def representations(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"": inputs, "prediction_": 10 * inputs}

    inputs = torch.tensor([[[1.0, 0.0], [3.0, 4.0]], [[5.0, 2.0], [7.0, 0.0]], [[0.0, 0.0], [2.0, 6.0]]])
    pooled: dict[str, torch.Tensor] = {}

    collapse_metrics(EncodesTwice(), [inputs], 2, torch.device("cpu"), pooled)

    assert {prefix: features.tolist() for prefix, features in pooled.items()} == {
        "": [[2, 2], [6, 1], [1, 3]],
        "prediction_": [[20, 20], [60, 10], [10, 30]],
    }


def test_the_spectrum_of_each_representation_is_drawn_from_its_own_features(tmp_path: pathlib.Path) -> None:
    pooled = {
        "": equal_singular_values(8),
        "context_encoder_": equal_singular_values(5),
        "prediction_": equal_singular_values(1),
    }

    training.log_diagnostics(tmp_path, 0, 3, {"rankme": 8.0}, "pretrain", pooled)

    drawn = {file.parent.name: file.read_bytes() for file in tmp_path.rglob("*.png")}
    for prefix, features in pooled.items():
        visualize.log_spectrum(tmp_path / "expected", 3, features, f"held_out_{prefix}spectrum")
    expected = {file.parent.name: file.read_bytes() for file in (tmp_path / "expected").rglob("*.png")}
    assert len(set(expected.values())) == 3
    assert drawn == expected
