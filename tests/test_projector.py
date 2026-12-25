"""The projector after the encoder, and what I-JEPA feeds through it."""

import pathlib

import pytest
import torch
from torch import nn

from jepa_playground import components, run, targets, training
from jepa_playground.projector import MLPProjector
from jepa_playground.variants.ijepa import train as ijepa_train
from tests.conftest import IJEPA_CONFIG, read_jsonl, shipped_config
from tests.test_components import tiny_overrides
from tests.test_losses import tiny_ijepa
from tests.test_regularizers import NumberedEncoder
from tests.test_train_smoke import run_main

CPU = torch.device("cpu")
# the encoder is 16 wide in tiny_overrides, so no width here can stand in for another.
PROJECTOR = ["model.projector=mlp", "model.projector_hidden=[28,24]", "model.projector_dimension=20"]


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


def test_the_mlp_projector_normalises_over_every_token_of_the_batch() -> None:
    projector = MLPProjector(1, [1], nn.ReLU, 1)
    with torch.no_grad():
        for layer in projector.modules():
            if isinstance(layer, nn.Linear):
                layer.weight.fill_(1)
                layer.bias.zero_()

    # the four tokens have mean 1 and standard deviation 1, so batch norm gives -1 and 1. Over each image it gives 0.
    projected = projector(torch.tensor([[[0.0], [0.0]], [[2.0], [2.0]]]))

    assert projected.flatten().tolist() == pytest.approx([0, 0, 1, 1], abs=1e-4)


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
    model.predictor.forward = lambda context, context_idx, target_idx: context + 1  # type: ignore[method-assign]

    terms = model(torch.zeros(2, 3, 8, 8), torch.tensor([[3], [1]]), [torch.tensor([[0], [2]])])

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


def test_ijepa_trains_with_a_projector_sigreg_and_no_target_normalization_in_one_command(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    overrides = [
        *tiny_overrides(tmp_path, "smooth_l1"),
        "model.projector=mlp",
        "loss.regularizer=sigreg",
        "loss.target_normalization=none",
        "logging.diagnostics_every=1",
    ]

    run_main(monkeypatch, training.main, IJEPA_CONFIG, overrides)

    path = run.run_dir(shipped_config(IJEPA_CONFIG, overrides))
    records = read_jsonl(path / "metrics.jsonl")
    assert [record["step"] for record in records if "regularizer_loss" in record] == [0, 1]
    assert [record["step"] for record in records if "rankme" in record] == [0, 1]
    saved = {key.split(".")[0] for key in torch.load(path / "ckpt.pt")["model"]}
    assert saved == {"context_encoder", "target_encoder", "projector", "target_projector", "predictor"}
