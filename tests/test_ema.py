"""Tests for the target-encoder EMA update."""

import pytest
import torch
from torch import nn

from jepa_playground.ema import ema_update


def scalar_module(value: float) -> nn.Linear:
    module = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        module.weight.fill_(value)
    return module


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
    with pytest.raises(RuntimeError, match="same number of tensors"):
        ema_update(nn.Linear(1, 1, bias=False), nn.Linear(1, 1), momentum=0.5)
