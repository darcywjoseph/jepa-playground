"""Tiny I-JEPA runs that fail in a known way, and what their logged metrics say about it."""

import pathlib
from collections.abc import Sequence
from typing import Any

import pytest
import torch
from PIL import Image

from jepa_playground import components, run
from jepa_playground.predictor import Positions, TransformerPredictor
from jepa_playground.variants.ijepa import train as ijepa_train
from jepa_playground.variants.ijepa.model import IJEPA
from tests.conftest import IJEPA_CONFIG, TINY_IMAGE_MODEL, as_overrides, read_jsonl, shipped_config


def train(tmp_path: pathlib.Path, name: str, *overrides: str) -> list[dict[str, Any]]:
    """Trains a tiny I-JEPA on the CPU and returns what it logged."""

    settings = {
        "runtime": {"device": "cpu"},
        "data": {"batch_size": 64, "num_workers": 0},
        "model": TINY_IMAGE_MODEL,
        "optimization": {"epochs": 1000},
        "run": {"dir": str(tmp_path), "name": name},
    }
    config = shipped_config(IJEPA_CONFIG, [*as_overrides(settings), *overrides])
    ijepa_train.train(config)
    return read_jsonl(run.run_dir(config) / "metrics.jsonl")


def test_the_logged_diagnostics_show_a_collapse_that_a_regularizer_prevents(tmp_path: pathlib.Path) -> None:
    def first_and_last(regularizer: str) -> list[dict[str, Any]]:
        records = train(
            tmp_path,
            regularizer,
            "data.fake_data=true",
            "loss.target=stopgrad",
            f"loss.regularizer={regularizer}",
            "optimization.lr=3e-3",
            "optimization.max_steps=100",
            "logging.diagnostics_every=99",
        )
        return [record for record in records if "rankme" in record]

    start, collapsed = first_and_last("none")
    _, healthy = first_and_last("vicreg")

    # over 20 seeds the collapsed runs end with rankme 1.16 to 1.33 and feature_std 0.007 to 0.015,
    # the regularised ones with 4.7 to 7.6 and 0.21 to 0.63.
    assert collapsed["rankme"] < 1.5 < start["rankme"]
    assert healthy["rankme"] > 3.5
    assert collapsed["feature_std"] < 0.02 < start["feature_std"]
    assert healthy["feature_std"] > 0.15
    for name in ("feature_std", "feature_std_min", "token_rankme"):
        assert collapsed[name] < 0.7 * start[name]
        assert healthy[name] > start[name]


def test_the_encoder_being_trained_shows_a_collapse_before_its_ema_copy_does(tmp_path: pathlib.Path) -> None:
    records = train(
        tmp_path,
        "ema",
        "data.fake_data=true",
        "optimization.lr=3e-3",
        "optimization.max_steps=100",
        "logging.diagnostics_every=99",
    )

    start, end = (record for record in records if "rankme" in record)
    # over 20 seeds the trained encoder ends with rankme 1.08 to 1.19 and its copy with 1.91 to 2.12, as it started.
    assert start["context_encoder_rankme"] == pytest.approx(start["rankme"], rel=0.01)
    assert end["context_encoder_rankme"] < 1.4 < 1.7 < end["rankme"]
    assert end["context_encoder_feature_std"] < 0.5 * end["feature_std"]


class Blind(TransformerPredictor):
    """The shipped predictor without its context: all it knows is the position it predicts."""

    def forward(
        self, context: torch.Tensor, positions: Positions | None = None, conditioning: torch.Tensor | None = None
    ) -> torch.Tensor:
        return super().forward(torch.zeros_like(context), positions, conditioning)


def mean_target_loss(model: IJEPA, batch: Sequence[Any]) -> torch.Tensor:
    """Returns the squared error of predicting, at each position, the mean of the batch's targets there."""

    images, _, _, target_idxs = batch
    with torch.no_grad():
        tokens = model.encode(images)
    targets = (tokens - tokens.mean(-1, keepdim=True)) / (tokens.var(-1, correction=0, keepdim=True) + 1e-5).sqrt()
    errors = (targets - targets.mean(dim=0)).square().mean(-1)  # [B, N]
    return torch.cat([errors.gather(1, idx) for idx in target_idxs], dim=1).mean()


def test_a_predictor_that_ignores_its_context_scores_the_same_as_the_mean_target(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # one colour per image, so the context gives the targets away to a predictor that reads it.
    folder = tmp_path / "data/train/colours"
    folder.mkdir(parents=True)
    colours = torch.randint(256, (32, 3), generator=torch.Generator().manual_seed(0))
    for index, colour in enumerate(colours.tolist()):
        Image.new("RGB", (32, 32), tuple(colour)).save(folder / f"{index}.png")

    step_of = ijepa_train.training_step

    def training_step(model: IJEPA, batch: Sequence[Any], step: int) -> dict[str, torch.Tensor]:
        return {"by_hand": mean_target_loss(model, batch), **step_of(model, batch, step)}

    monkeypatch.setattr(ijepa_train, "training_step", training_step)
    monkeypatch.setitem(components.PREDICTORS, "blind", Blind)

    def last(predictor: str) -> dict[str, Any]:
        logged, signals = train(
            tmp_path,
            predictor,
            "data.dataset=folder",
            f"data.data_dir={tmp_path / 'data'}",
            "data.batch_size=32",  # every image in every step
            f"model.predictor={predictor}",
            "loss.prediction=mse",  # the mean is its best constant prediction
            "optimization.lr=2e-2",
            "optimization.max_steps=201",
            "logging.log_every=200",
            "logging.diagnostics_every=200",
        )[-2:]
        assert signals["mean_target_loss"] == pytest.approx(logged["by_hand"], rel=1e-5)
        return {**logged, **signals}

    blind, seeing = last("blind"), last("transformer")

    assert blind["loss"] == pytest.approx(blind["mean_target_loss"], rel=0.1)
    assert seeing["loss"] < 0.25 * seeing["mean_target_loss"]
    # what the blind one outputs is the same for every image.
    assert blind["prediction_rankme"] == pytest.approx(1, abs=1e-3)
    assert blind["prediction_feature_std"] < 1e-5 < 0.1 < seeing["prediction_feature_std"]
