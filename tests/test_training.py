"""Tests of the training loop parts every method shares."""

import logging
import pathlib
from typing import NamedTuple

import torch

from jepa_playground import configure_logging, run, training


class Pair(NamedTuple):
    pixels: torch.Tensor
    action: torch.Tensor


class Noise(torch.utils.data.Dataset):
    """Sixteen items, each its index beside a fresh random number."""

    def __len__(self) -> int:
        return 16

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.tensor([index, torch.rand(()).item()])


def with_noise(items: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([torch.stack(items), torch.rand(len(items), 1)], dim=1)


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


def test_a_resume_keeps_the_fused_setting_of_the_optimiser_it_built_not_the_checkpoints(tmp_path: pathlib.Path) -> None:
    def adamw(fused: bool | None = None) -> torch.optim.AdamW:
        return torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], fused=fused)

    config = {"optimization": {"epochs": 2, "max_steps": None}, "run": {"seed": 0}}
    run.save_checkpoint(tmp_path, {"optimizer": adamw(fused=True).state_dict(), "epoch": 0, "step": 1})
    optimizer = adamw()

    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.zeros(1)))
    next(training.steps(config, tmp_path, loader, {"optimizer": optimizer}, torch.device("cpu")))

    assert [group["fused"] for group in optimizer.param_groups] == [None]


def test_a_loader_with_workers_keeps_them_and_draws_each_item_from_its_own_seed() -> None:
    loader = training.train_loader(Noise(), {"batch_size": 4, "num_workers": 2}, with_noise)
    torch.manual_seed(0)
    keys = list(loader.sampler)
    torch.manual_seed(0)
    again = list(loader.sampler)

    first = with_noise([loader.dataset[key] for key in keys[:4]])
    torch.rand(3)  # what a worker drew for an earlier epoch
    second = with_noise([loader.dataset[key] for key in keys[:4]])

    # the loader seeds its workers from its own generator, so starting them draws nothing an epoch's order uses.
    assert loader.persistent_workers and loader.generator is not None
    assert keys == again and sorted(index for index, _ in keys) == list(range(16))
    assert torch.equal(first, second) and first[:, 1:].unique().numel() == 8
