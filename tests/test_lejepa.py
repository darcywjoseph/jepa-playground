"""LeJEPA's loss and its views: what the model returns for views that agree, disagree or collapse."""

import functools
import pathlib
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from jepa_playground import components, losses, regularizers, targets
from jepa_playground.encoder import VisionTransformer
from jepa_playground.projector import MLPProjector
from jepa_playground.variants.lejepa import train as lejepa_train
from jepa_playground.variants.lejepa.model import LeJEPA
from tests.conftest import as_overrides, shipped_config
from tests.test_projector import Doubler
from tests.test_train_smoke import LEJEPA_CONFIG, TINY_LEJEPA_MODEL, clone_state, same_state

VIEWS = 4


def tiny_lejepa(**kwargs: Any) -> LeJEPA:
    torch.manual_seed(0)
    encoder = VisionTransformer(
        image_size=8, patch_size=4, embedding_dimension=16, depth=1, num_heads=2, class_token=True
    )
    return LeJEPA(encoder, nn.Linear(16, 24), MLPProjector(24, [32, 32], nn.ReLU, 8), VIEWS, **kwargs)


def views(num_images: int = 8) -> torch.Tensor:
    return torch.randn(num_images * VIEWS, 3, 8, 8, generator=torch.Generator().manual_seed(1))


def bare_lejepa(num_views: int, projector: nn.Module | None = None, **kwargs: Any) -> LeJEPA:
    """LeJEPA whose encoder and head give back what they get: the projection of each view of width 1 it is given."""

    return LeJEPA(nn.Identity(), nn.Identity(), projector or nn.Identity(), num_views, **kwargs)


def test_the_loss_is_the_prediction_loss_plus_the_weighted_penalty() -> None:
    terms = tiny_lejepa(regularizer_weight=0.25)(views(), step=3)

    assert set(terms) == {"loss", "prediction_loss", "regularizer_loss"}
    assert terms["prediction_loss"] > 0 and terms["regularizer_loss"] > 0
    assert terms["loss"].item() == pytest.approx((terms["prediction_loss"] + 0.25 * terms["regularizer_loss"]).item())


def test_two_views_projected_to_0_and_2_have_the_target_1_and_the_loss_1() -> None:
    model = bare_lejepa(2, regularizer=None)

    terms = model(torch.tensor([0.0, 2.0]).view(2, 1, 1))

    assert terms == {"loss": torch.tensor(1.0), "prediction_loss": torch.tensor(1.0)}
    assert model.comparison.compared.tolist() == [[[1.0]]]


class AddOne(nn.Module):
    def forward(self, context: torch.Tensor) -> torch.Tensor:
        return context + 1


def test_the_projections_are_what_is_compared_and_penalised_one_view_at_a_time() -> None:
    seen = []

    def total(embeddings: torch.Tensor, step: int) -> torch.Tensor:
        seen.append((embeddings.tolist(), step))
        return embeddings.sum()

    model = bare_lejepa(2, Doubler(), predictor=AddOne(), regularizer=total, regularizer_weight=0.5)
    terms = model(torch.tensor([0.0, 1.0, 2.0, 3.0]).view(4, 1, 1), step=7)

    # two images, whose views project to (0, 2) and (4, 6). The penalty is on the first view of each, then the second.
    assert seen == [([[0.0], [4.0]], 7), ([[2.0], [6.0]], 7)]
    # the predictions (1, 3) and (5, 7) miss the targets 1 and 5 by 0 and 2, and the penalties are 4 and 8.
    assert {name: term.item() for name, term in terms.items()} == {
        "loss": 5.0,
        "prediction_loss": 2.0,
        "regularizer_loss": 6.0,
    }


@pytest.mark.parametrize(
    ("prediction_loss", "target", "loss", "gradient"),
    [
        # the mean of 0, 0 and 3 is 1. Without the target's gradient each view gets a third of its own error's.
        (losses.l1, targets.STOPGRAD, 4 / 3, [-1 / 3, -1 / 3, 1 / 3]),
        # with it, each view also gets a third of the target's gradient, 1 / 3.
        (losses.l1, targets.BACKPROP, 4 / 3, [-2 / 9, -2 / 9, 4 / 9]),
        # the squared error's gradients cancel in the target, as the errors of the views sum to 0.
        (losses.mse, targets.STOPGRAD, 2, [-2 / 3, -2 / 3, 4 / 3]),
        (losses.mse, targets.BACKPROP, 2, [-2 / 3, -2 / 3, 4 / 3]),
    ],
)
def test_only_backprop_reaches_the_views_through_their_mean(
    prediction_loss: Callable[..., torch.Tensor], target: targets.Target, loss: float, gradient: list[float]
) -> None:
    images = torch.tensor([0.0, 0.0, 3.0]).view(3, 1, 1).requires_grad_()

    terms = bare_lejepa(3, prediction_loss=prediction_loss, target=target, regularizer=None)(images)
    terms["loss"].backward()

    assert terms["loss"].item() == pytest.approx(loss)
    assert images.grad is not None and images.grad.flatten().tolist() == pytest.approx(gradient)


def test_the_target_is_normalised_after_the_mean_and_the_diagnostics_see_both() -> None:
    model = bare_lejepa(2, target_normalization=targets.layer_norm, regularizer=None)

    # the mean of the views (1, 1) and (5, 9) is (3, 5), which the layer norm makes (-1, 1).
    terms = model(torch.tensor([[1.0, 1.0], [5.0, 9.0]]).view(2, 1, 2))

    assert terms["loss"].item() == pytest.approx((4 + 0 + 36 + 64) / 4, rel=1e-4)
    assert model.comparison.target.tolist() == [[[3.0, 5.0]]]
    assert model.comparison.compared.flatten().tolist() == pytest.approx([-1, 1], abs=1e-4)


def test_an_ema_target_is_refused() -> None:
    with pytest.raises(ValueError, match="no EMA copy"):
        bare_lejepa(2, target=targets.EMA)


def test_views_that_are_the_same_image_have_no_prediction_loss_and_views_that_differ_do() -> None:
    model = tiny_lejepa()
    one_per_image = views()[::VIEWS]

    same = model(one_per_image.repeat_interleave(VIEWS, dim=0))
    # the same images, grouped so that no group holds two views of one image.
    shuffled = model(one_per_image.repeat(VIEWS, 1, 1, 1))

    assert same["prediction_loss"].item() == pytest.approx(0, abs=1e-10)
    assert shuffled["prediction_loss"] > 1e-3


def test_the_penalty_is_averaged_over_views_with_the_same_directions() -> None:
    model = tiny_lejepa()
    batch = views()

    terms = model(batch, step=5)

    projections = model.projector(model.encode(batch).squeeze(1)).unflatten(0, (-1, VIEWS))
    per_view = [regularizers.sigreg(projections[:, view], 5) for view in range(VIEWS)]
    assert terms["regularizer_loss"].item() == pytest.approx(torch.stack(per_view).mean().item())


def test_every_parameter_gets_a_gradient_and_none_is_frozen() -> None:
    model = tiny_lejepa()

    model(views())["loss"].backward()

    assert all(parameter.requires_grad for parameter in model.parameters())
    assert all(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in model.parameters())


def test_without_a_regulariser_the_loss_is_the_prediction_loss_alone() -> None:
    batch = views()

    terms = tiny_lejepa(regularizer=None)(batch)

    assert set(terms) == {"loss", "prediction_loss"} and terms["loss"] == terms["prediction_loss"]
    assert terms["loss"].item() == pytest.approx(tiny_lejepa()(batch)["prediction_loss"].item())


@pytest.mark.parametrize(("name", "pooled"), [("class_token", [[[1.0, 2.0]]]), ("mean", [[[3.0, 4.0]]])])
def test_a_pool_takes_the_first_token_or_the_mean_of_all(name: str, pooled: list[Any]) -> None:
    tokens = torch.tensor([[[1.0, 2.0], [3.0, 9.0], [5.0, 1.0]]])

    assert components.POOLS[name](tokens).tolist() == pooled


@pytest.mark.parametrize("name", ["class_token", "mean"])
def test_encode_returns_the_head_of_the_class_token_or_of_the_mean_patch_token(name: str) -> None:
    overrides = [*as_overrides({"model": TINY_LEJEPA_MODEL}), "model.image_size=8", f"model.pool={name}"]
    model = lejepa_train.build_model(shipped_config(LEJEPA_CONFIG, overrides)).eval()
    images = views(2)

    tokens = model.encoder(images)
    pooled = tokens[:, 0] if name == "class_token" else tokens.mean(dim=1)
    assert tokens.shape == (2 * VIEWS, 4 + (name == "class_token"), 16)
    assert model.encode(images).shape == (2 * VIEWS, 1, 24)
    assert torch.equal(model.encode(images), model.head(pooled).unsqueeze(1))


def test_the_parts_after_the_head_take_its_width_when_there_is_no_projector() -> None:
    overrides = [*as_overrides({"model": TINY_LEJEPA_MODEL}), "model.projector=none", "model.image_size=8"]
    model = lejepa_train.build_model(shipped_config(LEJEPA_CONFIG, overrides))

    model(views(2))

    assert model.comparison.target.shape == (2, 1, 24)


class Noisy(TensorDataset):
    """An augmented dataset: each draw of an image is the image plus noise from torch's generator."""

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        image, label = super().__getitem__(index)
        return image + torch.rand(()) * 0.1, label


def test_a_batch_holds_the_views_of_an_image_next_to_each_other_with_its_label_repeated() -> None:
    images = torch.arange(3.0).reshape(3, 1, 1, 1).expand(3, 3, 2, 2)
    maker = components.build_views({"type": "augmented", "num_views": VIEWS}, grid_size=1)
    dataset: Any = maker.wrap(Noisy(images, torch.tensor([7, 8, 9])))

    torch.manual_seed(0)
    batch = maker([dataset[index] for index in range(len(dataset))])

    assert batch.inputs.shape == (3 * VIEWS, 3, 2, 2) and batch.masks == []
    assert batch.labels is not None and batch.labels.tolist() == [7] * VIEWS + [8] * VIEWS + [9] * VIEWS
    # the noise is drawn view by view, then image by image, and by nothing else.
    torch.manual_seed(0)
    noise = torch.stack([torch.rand(()) * 0.1 for _ in range(3 * VIEWS)])
    assert torch.equal(batch.inputs[:, 0, 0, 0], torch.arange(3.0).repeat_interleave(VIEWS) + noise)


def test_sigreg_tests_along_as_many_directions_as_the_config_says() -> None:
    config = shipped_config("lejepa/configs/cifar10_LeJEPA.yaml", ["loss.sigreg_num_slices=7"])

    regularizer = lejepa_train.build_model(config).regularizer

    assert isinstance(regularizer, functools.partial) and regularizer.keywords == {"num_slices": 7}


def test_the_online_probe_leaves_the_weights_as_they_are_without_it(tmp_path: pathlib.Path) -> None:
    weights = []
    for probe in ("false", "true"):
        values = {
            "runtime": {"device": "cpu"},
            "data": {"batch_size": 8, "num_workers": 0, "fake_data": True},
            "model": TINY_LEJEPA_MODEL,
            "optimization": {"max_steps": 3},
            "run": {"dir": str(tmp_path / probe)},
        }
        config = shipped_config(LEJEPA_CONFIG, [*as_overrides(values), f"eval.online_probe={probe}"])
        weights.append(clone_state(lejepa_train.train(config)))

    assert same_state(*weights)
