"""Tests of the training loop parts every method shares."""

import logging
import pathlib
import time
from typing import NamedTuple

import pytest
import torch

from jepa_playground import configure_logging, run, runtime, training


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


@pytest.mark.parametrize("decay_all", [False, True])
def test_build_optimizer_trains_every_module_and_decays_biases_and_norms_only_when_asked(decay_all: bool) -> None:
    modules = [torch.nn.Linear(2, 3), torch.nn.LayerNorm(3)]

    optimizer = training.build_optimizer(torch.device("cpu"), *modules, decay_biases_and_norms=decay_all)
    training.set_lr_and_weight_decay(optimizer, learning_rate=0.5, weight_decay=0.1)

    decays = {param: group["weight_decay"] for group in optimizer.param_groups for param in group["params"]}
    weight, bias = modules[0].parameters()
    rest = 0.1 if decay_all else 0.0
    assert decays == {weight: 0.1, bias: rest, **dict.fromkeys(modules[1].parameters(), rest)}


@pytest.mark.parametrize(("device", "fused"), [("cuda", True), ("cpu", None)])
def test_build_optimizer_uses_the_fused_kernel_on_cuda_only(device: str, fused: bool | None) -> None:
    optimizer = training.build_optimizer(torch.device(device), torch.nn.Linear(2, 2))

    assert [group["fused"] for group in optimizer.param_groups] == [fused, fused]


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


def test_a_loader_closes_as_soon_as_its_workers_exit() -> None:
    loader = training.train_loader(Noise(), {"batch_size": 4, "num_workers": 1}, with_noise)
    assert next(iter(loader)).shape == (4, 3)

    start = time.perf_counter()
    del loader

    assert time.perf_counter() - start < 4  # torch gives up on a worker after 5 seconds


def test_the_order_of_the_data_follows_the_run_seed_and_the_epoch(tmp_path_factory: pytest.TempPathFactory) -> None:
    loader = training.train_loader(Noise(), {"batch_size": 16, "num_workers": 0}, with_noise)

    def orders(seed: int) -> list[tuple[float, ...]]:
        config = {"optimization": {"epochs": 2, "max_steps": None}, "run": {"seed": seed}}
        batches = training.steps(config, tmp_path_factory.mktemp("run"), loader, {}, torch.device("cpu"))
        return [tuple(batch[:, 0].tolist()) for _, _, batch in batches]

    assert orders(0) == orders(0) and len({*orders(0), *orders(1)}) == 4


def test_a_loss_that_is_not_finite_stops_training_before_the_weights_change() -> None:
    model = torch.nn.Linear(2, 1)
    before = [parameter.clone() for parameter in model.parameters()]
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    device = torch.device("cpu")

    def training_step(model: torch.nn.Module, batch: torch.Tensor, step: int) -> dict[str, torch.Tensor]:
        return {"loss": model(batch).sum() * float("nan")}

    settings = runtime.setup(device, {"device": "cpu", "amp": "none", "compile": False})
    with pytest.raises(training.NonFiniteLoss, match="the loss is nan at step 7"):
        training.optimize(model, optimizer, training_step, torch.ones(1, 2), 7, device, settings)

    assert all(torch.equal(now, was) for now, was in zip(model.parameters(), before, strict=True))
