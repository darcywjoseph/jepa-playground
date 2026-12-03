"""Tests for the learning-rate and weight-decay schedules and the helpers the training loops share."""

import pytest
import torch
from torch import nn

from jepa_playground.utils import training_utils
from jepa_playground.utils.training_utils import linear_schedule, warmup_cosine_schedule

TOTAL = 110
WARMUP = 10


def cosine(step: int) -> float:
    return warmup_cosine_schedule(step, TOTAL, WARMUP, start=0.0, peak=1.0, end=0.1)


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (0, 0.0),  # start
        (5, 0.5),  # halfway through warmup
        (10, 1.0),  # peak at the end of warmup
        (60, 0.55),  # halfway through the cosine: mean of peak and end
        (110, 0.1),  # end
        (200, 0.1),  # held at end past total_steps
    ],
)
def test_warmup_cosine_known_values(step: int, expected: float) -> None:
    assert cosine(step) == pytest.approx(expected)


def test_warmup_cosine_rises_during_warmup_and_falls_after() -> None:
    values = [cosine(step) for step in range(TOTAL + 1)]
    warmup, decay = values[: WARMUP + 1], values[WARMUP:]
    assert all(a < b for a, b in zip(warmup, warmup[1:], strict=False))
    assert all(a > b for a, b in zip(decay, decay[1:], strict=False))


@pytest.mark.parametrize(("step", "expected"), [(0, 0.04), (50, 0.22), (100, 0.4), (250, 0.4)])
def test_linear_known_values(step: int, expected: float) -> None:
    assert linear_schedule(step, 100, start=0.04, end=0.4) == pytest.approx(expected)


def test_set_lr_and_weight_decay_leaves_the_no_decay_group_at_zero() -> None:
    optimizer = torch.optim.AdamW(training_utils.sort_parameter_groups(nn.Linear(2, 2)))

    training_utils.set_lr_and_weight_decay(optimizer, learning_rate=0.5, weight_decay=0.1)

    decay, no_decay = optimizer.param_groups
    assert (decay["lr"], decay["weight_decay"]) == (0.5, 0.1)
    assert (no_decay["lr"], no_decay["weight_decay"]) == (0.5, 0.0)


def test_embedding_std_is_zero_for_a_collapsed_encoder_and_positive_otherwise() -> None:
    inputs = torch.randn(8, 5, 3)  # [B, N, D]

    assert training_utils.embedding_std(nn.Identity(), inputs) > 0
    assert training_utils.embedding_std(nn.Identity(), torch.ones(8, 5, 3)) == 0
