"""Tests for the ways to make the target: an EMA copy, the same encoder without gradient, and with it."""

import pathlib

import pytest
import torch

from jepa_playground import run, targets, training
from jepa_playground.eval import online
from jepa_playground.views import Mask
from tests.conftest import IJEPA_CONFIG, TINY_IMAGE_MODEL, as_overrides, read_jsonl, shipped_config
from tests.test_losses import OffsetPredictor, tiny_ijepa, tiny_vjepa
from tests.test_train_smoke import run_main

SHARED = [targets.STOPGRAD, targets.BACKPROP]
MASKS = [Mask(torch.tensor([[2], [1]]), [torch.tensor([[0, 1], [2, 3]])])]


def target_branch_only(target: targets.Target) -> torch.Tensor:
    """The loss of a model whose predictor ignores the context, so a gradient can only come through the target."""

    model = tiny_ijepa(target=target)
    model.add_module("predictor", OffsetPredictor(torch.tensor([0.5, 1.0, 1.5, 2.0])))
    loss: torch.Tensor = model(torch.randn(2, 3, 8, 8), MASKS)["loss"]
    return loss


@pytest.mark.parametrize("target", [targets.EMA, targets.STOPGRAD])
def test_no_gradient_passes_through_the_target_branch_of_ema_and_stopgrad(target: targets.Target) -> None:
    assert not target_branch_only(target).requires_grad


def test_a_gradient_reaches_the_encoder_through_the_target_branch_of_backprop() -> None:
    model = tiny_ijepa(target=targets.BACKPROP)
    model.add_module("predictor", OffsetPredictor(torch.tensor([0.5, 1.0, 1.5, 2.0])))

    model(torch.randn(2, 3, 8, 8), MASKS)["loss"].backward()

    assert sum(param.grad.abs().sum() for param in model.context_encoder.parameters() if param.grad is not None) > 0


@pytest.mark.parametrize("target", SHARED)
def test_without_an_ema_copy_the_encoder_makes_the_targets_and_the_features(target: targets.Target) -> None:
    model = tiny_ijepa(target=target)
    images = torch.randn(2, 3, 8, 8)
    weights = [param.clone() for param in model.parameters()]

    assert not any(key.startswith("target_encoder.") for key in model.state_dict())
    assert torch.equal(model.encode(images), model.context_encoder(images))
    model.update_target_encoder(0.5)
    assert all(torch.equal(param, weight) for param, weight in zip(model.parameters(), weights, strict=True))


@pytest.mark.parametrize("target", targets.TARGETS.values())
def test_the_watched_tokens_are_the_target_tokens_of_the_whole_image(target: targets.Target) -> None:
    model = tiny_ijepa(target=target)
    images = torch.randn(2, 3, 8, 8)
    watched, _ = online.watch_target_tokens(model.evaluation_encoder)

    model(images, MASKS)

    assert torch.equal(watched["tokens"], model.encode(images))


def test_the_watched_tokens_stay_as_they_were_once_the_watch_is_removed() -> None:
    model = tiny_ijepa()
    watched, watching = online.watch_target_tokens(model.evaluation_encoder)
    model(torch.randn(2, 3, 8, 8), MASKS)
    kept = watched["tokens"]

    watching.remove()
    model(torch.randn(2, 3, 8, 8), MASKS)

    assert watched["tokens"] is kept


@pytest.mark.parametrize("target", SHARED)
@pytest.mark.parametrize("use_rope", [False, True], ids=["vjepa", "vjepa2"])
def test_a_video_model_without_an_ema_copy_makes_targets_and_features_with_its_encoder(
    target: targets.Target, use_rope: bool
) -> None:
    model = tiny_vjepa(use_rope=use_rope, embedding_dimension=24, target=target)
    videos = torch.randn(2, 3, 4, 8, 8)
    watched, _ = online.watch_target_tokens(model.evaluation_encoder)

    loss = model(videos, [Mask(torch.tensor([[4, 7], [5, 6]]), [torch.tensor([[0, 1], [2, 3]])])])["loss"]

    assert not any(key.startswith("target_encoder.") for key in model.state_dict())
    assert torch.equal(watched["tokens"], model.context_encoder(videos))
    assert torch.equal(model.encode(videos), model.context_encoder(videos))
    assert loss.requires_grad


def test_layer_norm_moves_each_token_on_its_own_to_mean_0_and_spread_1() -> None:
    normalized = targets.layer_norm(torch.tensor([[[1.0, 3.0], [10.0, 30.0]]]))

    torch.testing.assert_close(normalized, torch.tensor([[[-1.0, 1.0], [-1.0, 1.0]]]))


def test_every_target_trains_from_overrides_and_starts_from_the_same_loss(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged = {}
    for name in targets.TARGETS:
        overrides = as_overrides(
            {
                "runtime": {"device": "cpu"},
                "data": {"data_dir": str(tmp_path / "no-data"), "batch_size": 4, "num_workers": 0, "fake_data": True},
                "model": TINY_IMAGE_MODEL,
                "loss": {"target": name},
                "optimization": {"max_steps": 2},
                "run": {"dir": str(tmp_path / "runs"), "name": name},
                "logging": {"log_every": 1},
                "eval": {"online_probe": True, "knn_every": 1},
            }
        )
        run_main(monkeypatch, training.main, IJEPA_CONFIG, overrides)
        path = run.run_dir(shipped_config(IJEPA_CONFIG, overrides))
        logged[name] = [record for record in read_jsonl(path / "metrics.jsonl") if "rankme" not in record]
        has_copy = any(key.startswith("target_encoder.") for key in torch.load(path / "ckpt.pt")["model"])
        assert has_copy == (name == "ema")

    # an EMA copy starts equal to the encoder, so the first step differs in nothing but the gradient.
    first = {name: records[0]["loss"] for name, records in logged.items()}
    assert first["ema"] == first["stopgrad"] == first["backprop"]
    second = {records[1]["loss"] for records in logged.values()}
    assert len(second) == 3
    assert all("knn_acc" in records[-1] for records in logged.values())
