"""Tests for the EMA momentum schedule and target-encoder update."""

import pytest
import torch
from torch import nn

from jepa_playground.ema import ema_update, momentum_at


def scalar_module(value: float) -> nn.Linear:
    module = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        module.weight.fill_(value)
    return module


@pytest.mark.parametrize(("step", "expected"), [(0, 0.9), (50, 0.95), (100, 1.0), (150, 1.0)])
def test_momentum_moves_linearly_from_start_to_end_then_holds(step: int, expected: float) -> None:
    assert momentum_at(step, 100, start=0.9, end=1.0) == pytest.approx(expected)


def test_momentum_with_zero_total_steps_does_not_divide_by_zero() -> None:
    assert momentum_at(0, 0, start=0.9, end=1.0) == pytest.approx(0.9)
    assert momentum_at(3, 0, start=0.9, end=1.0) == pytest.approx(1.0)


def test_one_update_mixes_target_and_source_by_momentum() -> None:
    target, source = scalar_module(1.0), scalar_module(3.0)
    ema_update(target, source, momentum=0.75)
    assert target.weight.item() == pytest.approx(1.5)


def test_repeated_updates_close_the_gap_geometrically() -> None:
    # 3.0 + 0.5**3 * (1.0 - 3.0) = 2.75
    target, source = scalar_module(1.0), scalar_module(3.0)
    for _ in range(3):
        ema_update(target, source, momentum=0.5)
    assert target.weight.item() == pytest.approx(2.75)


@pytest.mark.parametrize(("momentum", "expected"), [(1.0, 1.0), (0.0, 3.0)])
def test_momentum_one_freezes_target_and_zero_copies_source(momentum: float, expected: float) -> None:
    target, source = scalar_module(1.0), scalar_module(3.0)
    ema_update(target, source, momentum=momentum)
    assert target.weight.item() == pytest.approx(expected)


def test_update_of_many_parameters_matches_the_formula_for_each() -> None:
    torch.manual_seed(0)
    target, source = nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8)), nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8))
    expected = [
        0.9 * target_param + 0.1 * source_param
        for target_param, source_param in zip(target.parameters(), source.parameters(), strict=True)
    ]

    ema_update(target, source, momentum=0.9)

    for param, value in zip(target.parameters(), expected, strict=True):
        torch.testing.assert_close(param, value)


def test_update_leaves_source_alone_and_builds_no_graph() -> None:
    target, source = scalar_module(1.0), scalar_module(3.0)
    ema_update(target, source, momentum=0.75)

    assert source.weight.item() == pytest.approx(3.0)
    for param in (target.weight, source.weight):
        assert param.requires_grad
        assert param.is_leaf
        assert param.grad is None


def test_modules_with_different_parameter_counts_raise() -> None:
    with pytest.raises(ValueError, match="target has 1 parameters but source has 2"):
        ema_update(nn.Linear(1, 1, bias=False), nn.Linear(1, 1), momentum=0.5)
