"""Tests for the regularisers against collapse, SIGReg and VICReg, and for I-JEPA trained with one."""

import functools
import pathlib
from typing import Any

import pytest
import torch
from torch import nn

from jepa_playground import regularizers, run, targets, training
from jepa_playground.variants.ijepa import train as ijepa_train
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa2 import train as vjepa2_train
from jepa_playground.views import Mask
from tests.conftest import IJEPA_CONFIG, TINY_IMAGE_MODEL, as_overrides, read_jsonl, shipped_config
from tests.test_losses import OffsetPredictor, tiny_ijepa
from tests.test_resume import vjepa2_probe_overrides, vjepa_probe_overrides
from tests.test_train_smoke import VJEPA2_CONFIG, VJEPA_CONFIG, run_main

MASKS = [Mask(torch.tensor([[2], [1]]), [torch.tensor([[0, 1], [2, 3]])])]


def samples(kind: str) -> torch.Tensor:
    torch.manual_seed(0)
    if kind == "normal":
        return torch.randn(256, 32)
    if kind == "collapsed":
        return torch.randn(1, 32).expand(256, -1)
    return torch.distributions.StudentT(2.0).sample((256, 32))


def whitened() -> torch.Tensor:
    """256 samples whose covariance is the identity."""

    centred = samples("normal") - samples("normal").mean(dim=0)
    values, vectors = torch.linalg.eigh(centred.T @ centred / 255)
    return centred @ vectors @ torch.diag(values.rsqrt()) @ vectors.T


def test_sigreg_is_small_for_normal_samples_and_large_for_collapsed_or_heavy_tailed_ones() -> None:
    # a finite standard normal sample scores about 1, not 0: its empirical characteristic function is noisy.
    assert regularizers.sigreg(samples("normal"), 0) < 2
    assert regularizers.sigreg(samples("collapsed"), 0) > 50
    assert regularizers.sigreg(samples("heavy tails"), 0) > 50


def test_sigreg_draws_the_same_directions_for_a_step_and_new_ones_for_the_next() -> None:
    x = samples("heavy tails")

    assert regularizers.sigreg(x, 3) == regularizers.sigreg(x, 3)
    assert regularizers.sigreg(x, 3) != regularizers.sigreg(x, 4)


def test_sigreg_averages_the_number_of_directions_it_is_given() -> None:
    x = samples("heavy tails")[:, :2]
    directions = torch.randn(2, 3, generator=torch.Generator().manual_seed(5))
    # numbers along one line have one direction to be tested along, so each score is of the direction alone.
    alone = [regularizers.sigreg(x @ (d / d.norm())[:, None], 0, num_slices=1) for d in directions.T]

    torch.testing.assert_close(regularizers.sigreg(x, 5, num_slices=3), torch.stack(alone).mean())


def test_sigreg_does_not_draw_from_the_global_random_state() -> None:
    torch.manual_seed(0)
    expected = torch.rand(1)

    torch.manual_seed(0)
    regularizers.sigreg(samples("normal"), 0)
    torch.manual_seed(0)
    regularizers.sigreg(torch.zeros(4, 8), 5)

    assert torch.equal(torch.rand(1), expected)


def test_the_vicreg_terms_are_zero_for_whitened_features_and_positive_for_collapsed_ones() -> None:
    assert regularizers.variance_term(whitened()).item() == 0
    assert regularizers.covariance_term(whitened()).item() == pytest.approx(0, abs=1e-6)
    assert regularizers.vicreg(whitened(), 0).item() == pytest.approx(0, abs=1e-6)

    # every dimension is constant: the standard deviation is sqrt(1e-4), so the hinge is 0.99.
    assert regularizers.variance_term(samples("collapsed")).item() == pytest.approx(0.99)
    # every dimension is the same signal: all 32 * 31 off-diagonal covariances are 1.
    one_signal = whitened()[:, :1].expand(-1, 32)
    assert regularizers.covariance_term(one_signal).item() == pytest.approx(31, rel=1e-4)


def test_vicreg_refuses_a_batch_of_one_whose_spread_it_cannot_measure() -> None:
    with pytest.raises(ValueError, match="at least two"):
        regularizers.vicreg(torch.randn(1, 8), 0)


@pytest.mark.parametrize("name", ["sigreg", "vicreg"])
def test_a_regulariser_is_float32_under_bf16_and_its_gradient_reaches_the_embeddings(name: str) -> None:
    embeddings = (0.1 * samples("normal")).requires_grad_()

    with torch.autocast("cpu", dtype=torch.bfloat16):
        penalty = getattr(regularizers, name)(embeddings.to(torch.bfloat16), 0)
    penalty.backward()

    assert penalty.dtype == torch.float32
    assert embeddings.grad is not None and embeddings.grad.abs().sum() > 0


def test_ijepa_adds_the_weighted_penalty_to_the_prediction_loss_and_returns_both_parts() -> None:
    plain = tiny_ijepa()(torch.ones(2, 3, 8, 8), MASKS)
    model = tiny_ijepa()
    model.regularizer, model.regularizer_weight = regularizers.sigreg, 0.5

    terms = model(torch.ones(2, 3, 8, 8), MASKS, step=1)

    assert plain.keys() == {"loss", "prediction_loss"}
    assert torch.equal(terms["prediction_loss"], plain["loss"]) and torch.equal(plain["prediction_loss"], plain["loss"])
    context = model.context_encoder(torch.ones(2, 3, 8, 8), keep_idx=MASKS[0].context_idx).mean(dim=1)
    assert torch.equal(terms["regularizer_loss"], regularizers.sigreg(context, 1))
    assert torch.equal(terms["loss"], terms["prediction_loss"] + 0.5 * terms["regularizer_loss"])


class NumberedEncoder(nn.Module):
    """Encoder stand-in: every number of token n is n."""

    def forward(self, x: torch.Tensor, keep_idx: torch.Tensor | None = None) -> torch.Tensor:
        idx = torch.arange(4).expand(x.size(0), -1) if keep_idx is None else keep_idx
        return idx[..., None].expand(-1, -1, 4).float()


@pytest.mark.parametrize(
    ("regularize_target", "penalty"),
    # tokens 3 and 1 are visible, whose mean is 2. The whole image is tokens 0 to 3, whose mean is 1.5.
    [(False, 2.0), (True, (2.0 + 1.5) / 2)],
    ids=["context", "context_and_target"],
)
def test_the_regulariser_sees_one_mean_per_image_of_the_context_and_if_asked_the_target_before_it_is_normalised(
    regularize_target: bool, penalty: float
) -> None:
    seen = []

    def mean(embeddings: torch.Tensor, step: int) -> torch.Tensor:
        seen.append((embeddings.shape, step))
        return embeddings.mean()

    model = tiny_ijepa(target=targets.BACKPROP, regularizer=mean, regularize_target=regularize_target)
    model.add_module("context_encoder", NumberedEncoder())
    model.add_module("predictor", OffsetPredictor(torch.zeros(4)))

    terms = model(torch.zeros(2, 3, 8, 8), [Mask(torch.tensor([[3], [1]]), [torch.tensor([[0], [2]])])], step=7)

    assert terms["regularizer_loss"].item() == penalty
    assert seen == [((2, 4), 7)] * (2 if regularize_target else 1)


class Scale(nn.Module):
    """Projector stand-in: multiplies by its one weight."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.weight * embeddings


@pytest.mark.parametrize(
    ("regularize_target", "gradient"),
    # each penalty is the weight of Scale times the mean above.
    [(False, 2.0), (True, (2.0 + 1.5) / 2)],
    ids=["context", "context_and_target"],
)
def test_the_gradient_of_the_penalty_comes_through_everything_the_regulariser_sees(
    regularize_target: bool, gradient: float
) -> None:
    model = tiny_ijepa(
        target=targets.BACKPROP,
        regularizer=lambda embeddings, step: embeddings.mean(),
        regularize_target=regularize_target,
        projector=Scale(),
    )
    model.add_module("context_encoder", NumberedEncoder())
    model.add_module("predictor", OffsetPredictor(torch.zeros(4)))

    terms = model(torch.zeros(2, 3, 8, 8), [Mask(torch.tensor([[3], [1]]), [torch.tensor([[0], [2]])])])
    terms["regularizer_loss"].backward()

    [weight] = model.projector.parameters()
    assert weight.grad is not None and weight.grad.item() == gradient


@pytest.mark.parametrize(("name", "regularize_target"), [("context", False), ("context_and_target", True)])
@pytest.mark.parametrize(
    ("train", "config_path"),
    [(ijepa_train, IJEPA_CONFIG), (vjepa_train, VJEPA_CONFIG)],
    ids=["ijepa", "vjepa"],
)
def test_a_method_takes_what_its_regulariser_sees_and_sigregs_number_of_slices_from_the_config(
    train: Any, config_path: str, name: str, regularize_target: bool
) -> None:
    chosen = ["loss.regularizer=sigreg", "loss.sigreg_num_slices=7", f"loss.regularizer_input={name}"]

    model = train.build_model(shipped_config(config_path, chosen))

    assert model.regularize_target is regularize_target
    assert isinstance(model.regularizer, functools.partial) and model.regularizer.keywords == {"num_slices": 7}


@pytest.mark.parametrize("regularizer", ["sigreg", "vicreg"])
def test_overrides_train_ijepa_without_an_ema_copy_and_log_the_penalty_on_its_own(
    regularizer: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    overrides = as_overrides(
        {
            "runtime": {"device": "cpu"},
            "data": {"data_dir": str(tmp_path / "no-data"), "batch_size": 4, "num_workers": 0, "fake_data": True},
            "model": TINY_IMAGE_MODEL,
            "loss": {"target": "stopgrad", "regularizer": regularizer, "regularizer_weight": 0.25},
            "optimization": {"max_steps": 2},
            "run": {"dir": str(tmp_path / "runs")},
            "logging": {"log_every": 1},
        }
    )

    run_main(monkeypatch, training.main, IJEPA_CONFIG, overrides)

    config = shipped_config(IJEPA_CONFIG, overrides)
    assert ijepa_train.build_model(config).target is targets.STOPGRAD
    records = [record for record in read_jsonl(run.run_dir(config) / "metrics.jsonl") if "loss" in record]
    assert len(records) == 2
    for record in records:
        assert record["regularizer_loss"] > 0
        assert record["loss"] == pytest.approx(record["prediction_loss"] + 0.25 * record["regularizer_loss"])


@pytest.mark.parametrize(
    ("train", "config_path", "overrides"),
    [(vjepa_train, VJEPA_CONFIG, vjepa_probe_overrides), (vjepa2_train, VJEPA2_CONFIG, vjepa2_probe_overrides)],
    ids=["vjepa", "vjepa2"],
)
def test_overrides_train_a_video_variant_without_an_ema_copy_and_with_sigreg(
    train: Any, config_path: str, overrides: Any, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chosen = [*overrides(tmp_path), "loss.target=stopgrad", "loss.regularizer=sigreg", "loss.regularizer_weight=0.25"]

    run_main(monkeypatch, training.main, config_path, chosen)

    path = run.run_dir(shipped_config(config_path, chosen))
    assert not any(key.startswith("target_encoder.") for key in torch.load(path / "ckpt.pt")["model"])
    records = read_jsonl(path / "metrics.jsonl")
    steps = [record for record in records if "loss" in record]
    assert steps and any("knn_acc" in record for record in records)
    for record in steps:
        assert record["regularizer_loss"] > 0 and "probe_loss" in record
        assert record["loss"] == pytest.approx(record["prediction_loss"] + 0.25 * record["regularizer_loss"])
