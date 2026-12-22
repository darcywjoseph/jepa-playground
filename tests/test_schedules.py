"""Tests for the learning-rate and weight-decay schedules and the helpers the training loops share."""

import pytest
import torch
from torch import nn

from jepa_playground import training
from jepa_playground.training import linear_schedule, warmup_cosine_schedule, warmup_hold_decay_schedule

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


def test_linear_with_zero_total_steps_does_not_divide_by_zero() -> None:
    assert linear_schedule(0, 0, start=0.9, end=1.0) == pytest.approx(0.9)
    assert linear_schedule(3, 0, start=0.9, end=1.0) == pytest.approx(1.0)


def test_set_lr_and_weight_decay_leaves_the_no_decay_group_at_zero() -> None:
    optimizer = torch.optim.AdamW(training.sort_parameter_groups(nn.Linear(2, 2)))

    training.set_lr_and_weight_decay(optimizer, learning_rate=0.5, weight_decay=0.1)

    decay, no_decay = optimizer.param_groups
    assert (decay["lr"], decay["weight_decay"]) == (0.5, 0.1)
    assert (no_decay["lr"], no_decay["weight_decay"]) == (0.5, 0.0)


@pytest.mark.parametrize(
    ("total", "fraction", "expected"), [(100, 0.05, 5), (6, 0.05, 0), (10, 0.0, 0), (250, 0.01, 2), (150, 0.01, 2)]
)
def test_warmup_steps_are_the_nearest_whole_share_of_the_run(total: int, fraction: float, expected: int) -> None:
    assert training.warmup_steps(total, fraction) == expected


def test_a_warmup_share_outside_the_run_is_refused() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        training.warmup_steps(100, 1.5)


def test_set_cosine_schedule_sets_both_values_and_holds_the_weight_decay_without_a_final_one() -> None:
    parameters = [{"params": [torch.nn.Parameter(torch.zeros(1))], "decay": True}]
    optimizer = torch.optim.AdamW(parameters)
    section = {"start_lr": 0.0, "lr": 1.0, "final_lr": 0.0, "weight_decay": 0.1}

    assert training.set_cosine_schedule(optimizer, section, 5, 20, 10) == (0.5, 0.1)
    assert (optimizer.param_groups[0]["lr"], optimizer.param_groups[0]["weight_decay"]) == (0.5, 0.1)
    falling = {**section, "final_weight_decay": 0.3}
    assert training.set_cosine_schedule(optimizer, falling, 20, 20, 10) == (0.0, 0.3)


@pytest.mark.parametrize(
    ("step", "expected"), [(0, 0.1), (5, 0.55), (10, 1.0), (50, 1.0), (80, 1.0), (90, 0.5), (100, 0.0), (120, 0.0)]
)
def test_warmup_hold_decay_rises_holds_the_peak_and_falls_in_lines(step: int, expected: float) -> None:
    value = warmup_hold_decay_schedule(step, 100, warmup_steps=10, decay_steps=20, start=0.1, peak=1.0, end=0.0)

    assert value == pytest.approx(expected)


def test_warmup_hold_decay_without_a_warmup_or_a_decay_holds_the_peak() -> None:
    assert [warmup_hold_decay_schedule(step, 10, 0, 0, 0.1, 1.0, 0.0) for step in (0, 5, 9)] == [1.0, 1.0, 1.0]
