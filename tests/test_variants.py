"""The variant registry: what every registered train module and model provide, and who may name a variant."""

import pathlib
import re

import pytest
import torch

import jepa_playground
from jepa_playground import bench, variants
from tests.test_bench import tiny_config

CPU = torch.device("cpu")


@pytest.mark.parametrize("variant", list(variants.VARIANTS))
def test_a_registered_variant_builds_steps_and_encodes(variant: str, tmp_path: pathlib.Path) -> None:
    config = tiny_config(variant, tmp_path)
    module = variants.train_module(config)
    model, optimizer, loader, *_ = module.build(config, CPU, variants.final_phase(config))
    batch, batch_size = bench.fixed_batch(loader)

    losses = module.training_step(model, batch, 0)
    tokens = model.encode(batch[0])

    assert all(value.shape == () for value in losses.values())
    losses["loss"].backward()
    trained = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    assert all(parameter.grad is not None for parameter in trained)
    # a world model keeps the frames of a clip apart: [B, T, N, D].
    assert tokens.ndim in (3, 4) and len(tokens) == batch_size


def test_no_module_outside_the_variants_package_imports_from_a_variant() -> None:
    package = pathlib.Path(jepa_playground.__file__).parent
    shared = [file for file in package.rglob("*.py") if "variants" not in file.relative_to(package).parts]

    assert shared
    for file in shared:
        found = re.findall(r"^\s*(?:from|import)\s+jepa_playground\.variants\.\w.*$", file.read_text(), re.MULTILINE)
        assert not found, f"{file} names a variant: {found}"
