"""Tests of the training loop parts every method shares."""

from typing import NamedTuple

import torch

from jepa_playground import fit


class Pair(NamedTuple):
    pixels: torch.Tensor
    action: torch.Tensor


def test_to_device_moves_every_tensor_however_nested_and_keeps_the_containers() -> None:
    batch = ([torch.zeros(2), {"actions": torch.ones(3), "name": "x"}], Pair(torch.zeros(1), torch.ones(1)))

    moved = fit.to_device(batch, torch.device("meta"))

    (images, extras), pair = moved
    assert isinstance(moved, tuple) and isinstance(pair, Pair) and extras["name"] == "x"
    assert all(tensor.is_meta for tensor in (images, extras["actions"], pair.pixels, pair.action))
