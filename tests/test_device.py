"""Tests for device selection."""

from unittest import mock

import pytest
import torch

from jepa_playground.utils.training_utils import pick_device


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_prefers_cuda_then_mps_then_cpu(cuda: bool, mps: bool, expected: str) -> None:
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=cuda),
        mock.patch.object(torch.backends.mps, "is_available", return_value=mps),
    ):
        assert pick_device("auto") == torch.device(expected)


def test_cpu_can_be_forced_when_an_accelerator_exists() -> None:
    with mock.patch.object(torch.cuda, "is_available", return_value=True):
        assert pick_device("cpu") == torch.device("cpu")


def test_unavailable_device_names_the_config_key() -> None:
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=False),
        pytest.raises(RuntimeError, match="runtime.device"),
    ):
        pick_device("cuda")


def test_unknown_name_names_the_config_key() -> None:
    with pytest.raises(ValueError, match="runtime.device"):
        pick_device("gpu")
