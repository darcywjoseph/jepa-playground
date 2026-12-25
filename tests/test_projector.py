"""The projector after the encoder, and what the masked methods feed through it."""

import pathlib
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import nn

from jepa_playground import components, run, targets, training
from jepa_playground.projector import MLPProjector
from jepa_playground.variants.ijepa import train as ijepa_train
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa2 import train as vjepa2_train
from jepa_playground.views import Mask
from tests.conftest import IJEPA_CONFIG, read_jsonl, shipped_config
from tests.test_components import tiny_overrides
from tests.test_losses import tiny_ijepa
from tests.test_regularizers import NumberedEncoder
from tests.test_resume import vjepa2_overrides, vjepa_overrides
from tests.test_train_smoke import VJEPA2_CONFIG, VJEPA_CONFIG, run_main

CPU = torch.device("cpu")
# the encoder is 16 wide in tiny_overrides and 24 in the video ones, so no width here can stand in for another.
PROJECTOR = ["model.projector=mlp", "model.projector_hidden=[28,24]", "model.projector_dimension=20"]
METHODS: dict[str, tuple[Any, str, Callable[[pathlib.Path], list[str]]]] = {
    "ijepa": (ijepa_train, IJEPA_CONFIG, lambda tmp_path: tiny_overrides(tmp_path, "smooth_l1")),
    "vjepa": (vjepa_train, VJEPA_CONFIG, vjepa_overrides),
    "vjepa2": (vjepa2_train, VJEPA2_CONFIG, vjepa2_overrides),
}


class Doubler(nn.Module):
    """Projector stand-in: gives back twice what it is given."""

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return 2 * embeddings


def test_the_mlp_projector_has_the_widths_and_the_activation_it_is_given() -> None:
    projector = MLPProjector(5, [7, 6], nn.ReLU, 3)

    assert projector(torch.randn(2, 4, 5)).shape == (2, 4, 3)
    assert projector(torch.randn(8, 5)).shape == (8, 3)
    linear = [(layer.in_features, layer.out_features) for layer in projector.modules() if isinstance(layer, nn.Linear)]
    assert linear == [(5, 7), (7, 6), (6, 3)]
    assert sum(isinstance(layer, nn.ReLU) for layer in projector.modules()) == 2


def summing(projector: nn.Module) -> nn.Module:
    """Makes each linear layer of projector give the sum of what it gets, and returns it."""

    with torch.no_grad():
        for layer in projector.modules():
            if isinstance(layer, nn.Linear):
                layer.weight.fill_(1)
                layer.bias.zero_()
    return projector


def test_the_mlp_projector_normalises_over_every_token_of_the_batch() -> None:
    projector = summing(MLPProjector(1, [1], nn.ReLU, 1))

    # the four tokens have mean 1 and standard deviation 1, so batch norm gives -1 and 1. Over each image it gives 0.
    projected = projector(torch.tensor([[[0.0], [0.0]], [[2.0], [2.0]]]))

    assert projected.flatten().tolist() == pytest.approx([0, 0, 1, 1], abs=1e-4)


@pytest.mark.parametrize(("activation", "values"), [("relu", [0.0, 1.0]), ("gelu", [-0.158655, 0.841345])])
def test_the_projector_has_the_activation_the_config_names(activation: str, values: list[float]) -> None:
    sizes = {"embedding_dimension": 1, "projector_hidden": [1], "projector_dimension": 1}
    projector = summing(components.build_projector({**sizes, "projector": "mlp", "projector_activation": activation}))

    # batch norm gives -1 and 1. GELU multiplies each by the share of a standard normal below it, 0.158655 and 0.841345.
    assert projector(torch.tensor([[[0.0], [2.0]]])).flatten().tolist() == pytest.approx(values, abs=1e-4)


def test_the_ema_copy_of_the_projector_normalises_by_the_batch_as_the_trained_one_does() -> None:
    model = tiny_ijepa(
        prediction_loss=nn.functional.l1_loss,
        target_normalization=targets.unchanged,
        projector=summing(MLPProjector(4, [1], nn.ReLU, 1)),
    )
    model.add_module("context_encoder", NumberedEncoder())
    model.add_module("target_encoder", NumberedEncoder())
    model.add_module("predictor", nn.Module())
    model.predictor.forward = lambda context, positions: torch.zeros(2, 1, 1)  # type: ignore[method-assign]

    terms = model(torch.zeros(2, 3, 8, 8), [Mask(torch.tensor([[0], [1]]), [torch.tensor([[3], [3]])])])

    # the four numbers of token n sum to 4n, whose mean is 6 and variance 20, so token 3 gives (12 - 6) / sqrt(20).
    assert terms["loss"].item() == pytest.approx(6 / 20**0.5, abs=1e-4)


def test_the_ema_copy_of_the_projector_keeps_its_own_running_statistics() -> None:
    model = tiny_ijepa(projector=MLPProjector(4, [5], nn.ReLU, 4))
    copied, trained = (dict(part.named_buffers()) for part in (model.target_projector, model.projector))
    assert len(copied) == 3
    for buffers, value in ((copied, 2), (trained, 6)):
        for buffer in buffers.values():
            buffer.fill_(value)

    model.update_target_encoder(0.75)

    assert all((buffer == 2).all() for buffer in copied.values())


def test_ijepa_predicts_compares_and_penalises_projected_embeddings() -> None:
    model = tiny_ijepa(
        prediction_loss=nn.functional.l1_loss,
        target=targets.BACKPROP,
        regularizer=lambda embeddings, step: embeddings.mean(),
        regularizer_weight=0.5,
        target_normalization=targets.unchanged,
        regularize_target=True,
        projector=Doubler(),
    )
    model.add_module("context_encoder", NumberedEncoder())
    model.add_module("predictor", nn.Module())
    model.predictor.forward = lambda context, positions: context + 1  # type: ignore[method-assign]

    terms = model(torch.zeros(2, 3, 8, 8), [Mask(torch.tensor([[3], [1]]), [torch.tensor([[0], [2]])])])

    # the visible tokens 3 and 1 project to 6 and 2, so the predictions are 7 and 3 for targets 0 and 4.
    assert terms["prediction_loss"].item() == 4.0
    # the context's mean is 4 and the whole image's 3.
    assert terms["regularizer_loss"].item() == 3.5
    assert terms["loss"].item() == 5.75


def test_the_predictor_the_loss_and_the_regulariser_get_the_projected_width_and_evaluation_the_encoders(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    widths: dict[str, set[int]] = {"loss": set(), "regularizer": set()}

    def prediction_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        widths["loss"] |= {prediction.size(-1), target.size(-1)}
        return nn.functional.mse_loss(prediction, target)

    def regularizer(embeddings: torch.Tensor, step: int) -> torch.Tensor:
        widths["regularizer"].add(embeddings.size(-1))
        return embeddings.square().mean()

    monkeypatch.setitem(components.PREDICTION_LOSSES, "mse", prediction_loss)
    monkeypatch.setitem(components.REGULARIZERS, "vicreg", regularizer)
    overrides = [*tiny_overrides(tmp_path, "mse"), *PROJECTOR, "loss.regularizer=vicreg"]
    model, optimizer, loader, _ = ijepa_train.build(shipped_config(IJEPA_CONFIG, overrides), CPU)
    batch = next(iter(loader))

    ijepa_train.training_step(model, batch, 0)["loss"].backward()

    assert widths == {"loss": {20}, "regularizer": {20}}
    assert model.get_parameter("predictor.input_projection.weight").shape == (16, 20)
    assert model.get_parameter("predictor.output_projection.weight").shape == (20, 16)
    assert model.encode(batch[0]).size(-1) == 16
    trained = {id(param) for group in optimizer.param_groups for param in group["params"]}
    assert trained == {id(param) for param in model.parameters() if param.requires_grad}
    assert all(param.grad is not None for param in model.projector.parameters())
    assert all(param.grad is None for param in model.target_projector.parameters())


@pytest.mark.parametrize("name", ["vjepa", "vjepa2"])
def test_a_video_method_trains_its_projector_and_not_the_ema_copy(name: str, tmp_path: pathlib.Path) -> None:
    train, config_path, overrides = METHODS[name]
    config = shipped_config(config_path, [*overrides(tmp_path), *PROJECTOR])
    model, optimizer, loader, _ = train.build(config, CPU, "pretrain")
    batch = next(iter(loader))

    vjepa_train.training_step(model, batch, 0)["loss"].backward()

    trained = {id(param) for group in optimizer.param_groups for param in group["params"]}
    assert trained == {id(param) for param in model.parameters() if param.requires_grad}
    assert all(param.grad is not None for param in model.projector.parameters())
    assert all(param.grad is None for param in model.target_projector.parameters())
    assert model.encode(batch[0]).size(-1) == 24


def test_the_vjepa2_cooldown_starts_from_the_pretrained_projector_and_its_ema_copy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def projectors(model: nn.Module) -> dict[str, torch.Tensor]:
        parts = ("projector.", "target_projector.")
        return {key: value.clone() for key, value in model.state_dict().items() if key.startswith(parts)}

    starts, ends = [], []
    train_masked = training.train_masked

    def recorded(*args: Any) -> Any:
        model = args[4]
        starts.append(projectors(model))
        probe = train_masked(*args)
        ends.append(projectors(model))
        return probe

    monkeypatch.setattr(training, "train_masked", recorded)
    run_main(monkeypatch, training.main, VJEPA2_CONFIG, [*vjepa2_overrides(tmp_path), *PROJECTOR])

    pretrained, cooldown = ends[0], starts[1]
    assert {key.split(".")[0] for key in pretrained} == {"projector", "target_projector"}
    assert cooldown.keys() == pretrained.keys()
    assert all(torch.equal(cooldown[key], value) for key, value in pretrained.items())


def test_the_ema_copy_of_the_projector_starts_equal_and_moves_by_the_momentum(tmp_path: pathlib.Path) -> None:
    config = shipped_config(IJEPA_CONFIG, [*tiny_overrides(tmp_path, "mse"), *PROJECTOR])
    model = ijepa_train.build_model(config)
    copied, trained = (list(part.parameters()) for part in (model.target_projector, model.projector))
    assert len(copied) == 10
    assert all(torch.equal(*pair) and pair[0] is not pair[1] for pair in zip(copied, trained, strict=True))
    with torch.no_grad():
        for param in copied:
            param.fill_(2.0)
        for param in trained:
            param.fill_(6.0)

    model.update_target_encoder(0.75)

    assert all((param == 3.0).all() for param in copied)
    assert all((param == 6.0).all() for param in trained)


def test_without_a_projector_the_model_has_no_weights_for_one() -> None:
    assert not any("projector" in key for key in tiny_ijepa().state_dict())


@pytest.mark.parametrize("name", ["ijepa", "vjepa", "vjepa2"])
def test_a_method_trains_with_a_projector_sigreg_and_no_target_normalization_in_one_command(
    name: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, config_path, method_overrides = METHODS[name]
    overrides = [
        *method_overrides(tmp_path),
        "model.projector=mlp",
        "loss.regularizer=sigreg",
        "loss.regularizer_input=context",
        "loss.target_normalization=none",
        "logging.diagnostics_every=1",
    ]

    run_main(monkeypatch, training.main, config_path, overrides)

    path = run.run_dir(shipped_config(config_path, overrides))
    records = read_jsonl(path / "metrics.jsonl")
    steps = [record["step"] for record in records if "loss" in record]
    assert steps[:2] == [0, 1]
    assert [record["step"] for record in records if "regularizer_loss" in record] == steps
    assert [record["step"] for record in records if "rankme" in record] == steps
    saved = {key.split(".")[0] for key in torch.load(path / "ckpt.pt")["model"]}
    assert saved == {"context_encoder", "target_encoder", "projector", "target_projector", "predictor"}
