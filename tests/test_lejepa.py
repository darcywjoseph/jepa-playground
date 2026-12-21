"""LeJEPA's loss and its views: what the model returns for views that agree, disagree or collapse."""

import functools

import pytest
import torch
from torch.utils.data import TensorDataset

from jepa_playground import regularizers
from jepa_playground.encoder import VisionTransformer
from jepa_playground.variants.lejepa import train as lejepa_train
from jepa_playground.variants.lejepa.model import LeJEPA
from tests.conftest import shipped_config

VIEWS = 4


def tiny_lejepa(class_token: bool = True, **kwargs: object) -> LeJEPA:
    torch.manual_seed(0)
    encoder = VisionTransformer(
        image_size=8, patch_size=4, embedding_dimension=16, depth=1, num_heads=2, class_token=class_token
    )
    return LeJEPA(encoder, 16, VIEWS, head_dimension=24, projector_hidden=32, projector_dimension=8, **kwargs)  # type: ignore[arg-type]


def views(num_images: int = 8) -> torch.Tensor:
    return torch.randn(num_images * VIEWS, 3, 8, 8, generator=torch.Generator().manual_seed(1))


def test_the_loss_is_the_prediction_loss_plus_the_weighted_penalty() -> None:
    terms = tiny_lejepa(regularizer_weight=0.25)(views(), step=3)

    assert set(terms) == {"loss", "prediction_loss", "regularizer_loss"}
    assert terms["prediction_loss"] > 0 and terms["regularizer_loss"] > 0
    assert terms["loss"].item() == pytest.approx((terms["prediction_loss"] + 0.25 * terms["regularizer_loss"]).item())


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

    assert set(terms) == {"loss"}
    assert terms["loss"].item() == pytest.approx(tiny_lejepa()(batch)["prediction_loss"].item())


@pytest.mark.parametrize("class_token", [True, False])
def test_encode_returns_the_head_of_the_class_token_or_without_one_of_the_mean_patch_token(class_token: bool) -> None:
    model = tiny_lejepa(class_token)
    images = views(2)

    tokens = model.encoder(images)
    pooled = tokens[:, 0] if class_token else tokens.mean(dim=1)
    assert tokens.shape == (2 * VIEWS, 4 + class_token, 16)
    assert model.encode(images).shape == (2 * VIEWS, 1, 24)
    assert torch.equal(model.encode(images), model.head(pooled).unsqueeze(1))


def test_a_batch_holds_the_views_of_an_image_next_to_each_other_with_its_label_repeated() -> None:
    class Noisy(TensorDataset):
        def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
            image, label = super().__getitem__(index)
            return image + torch.rand(()) * 0.1, label

    images = torch.arange(3.0).reshape(3, 1, 1, 1).expand(3, 3, 2, 2)
    dataset = lejepa_train.Views(Noisy(images, torch.tensor([7, 8, 9])), VIEWS)

    batch, labels = lejepa_train.flatten_views([dataset[index] for index in range(len(dataset))])

    assert batch.shape == (3 * VIEWS, 3, 2, 2)
    assert labels.tolist() == [7] * VIEWS + [8] * VIEWS + [9] * VIEWS
    # each view is its image plus less than 0.1, and no two views of an image are the same draw.
    assert batch.floor().mean(dim=(1, 2, 3)).tolist() == [0.0] * VIEWS + [1.0] * VIEWS + [2.0] * VIEWS
    assert len(batch[:VIEWS, 0, 0, 0].unique()) == VIEWS


def test_sigreg_tests_along_as_many_directions_as_the_config_says() -> None:
    config = shipped_config("lejepa/configs/cifar10_LeJEPA.yaml", ["loss.sigreg_projections=7"])

    regularizer = lejepa_train.build_model(config).regularizer

    assert isinstance(regularizer, functools.partial) and regularizer.keywords == {"projections": 7}
