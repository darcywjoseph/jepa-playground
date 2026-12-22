"""Tests of the training loop parts every method shares."""

import logging
from typing import NamedTuple

import torch

from jepa_playground import configure_logging, training


class Pair(NamedTuple):
    pixels: torch.Tensor
    action: torch.Tensor


def test_to_device_moves_every_tensor_however_nested_and_keeps_the_containers() -> None:
    batch = ([torch.zeros(2), {"actions": torch.ones(3), "name": "x"}], Pair(torch.zeros(1), torch.ones(1)))

    moved = training.to_device(batch, torch.device("meta"))

    (images, extras), pair = moved
    assert isinstance(moved, tuple) and isinstance(pair, Pair) and extras["name"] == "x"
    assert all(tensor.is_meta for tensor in (images, extras["actions"], pair.pixels, pair.action))


def test_configure_logging_shows_the_package_info_lines_and_keeps_a_level_set_beforehand() -> None:
    package = logging.getLogger("jepa_playground")
    original = package.level
    try:
        package.setLevel(logging.NOTSET)
        configure_logging()
        assert package.level == logging.INFO
        package.setLevel(logging.WARNING)
        configure_logging()
        assert package.level == logging.WARNING
    finally:
        package.setLevel(original)
