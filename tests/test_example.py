"""The loss, gradients and target encoder of the example method, against numbers worked out by hand."""

import pathlib

import pytest
import torch
from torch import nn

from jepa_playground import losses, run, targets
from jepa_playground.config import load_config
from jepa_playground.encoder import VisionTransformer, gather_tokens
from jepa_playground.example import train as example
from jepa_playground.jepa import JEPA
from jepa_playground.predictor import Positions, TransformerPredictor
from jepa_playground.views import Mask
from tests.conftest import TINY_IMAGE_MODEL, as_overrides

CONFIG = str(pathlib.Path(example.__file__).with_name("config.yaml"))


class Scale(nn.Module):
    """An encoder whose token is the input's number at that place, times its one weight."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))

    def forward(self, inputs: torch.Tensor, keep_idx: torch.Tensor | None = None) -> torch.Tensor:
        return self.weight * (inputs if keep_idx is None else gather_tokens(inputs, keep_idx))


class MeanPlusPosition(nn.Module):
    """Predicts, at each position, the mean of the context plus the position's index."""

    def forward(self, context: torch.Tensor, positions: Positions) -> torch.Tensor:
        return context.mean(dim=1, keepdim=True) + positions.target_idx[..., None]


# The input's tokens are 1, 2, 3, 4. The mask shows the first two and asks for the others, each a target of its own.
# The encoder's weight w is 2, so the context is 2, 4 and the predictions are 3 + 2 and 3 + 3. The penalty is the mean
# of the context, 3, plus the step, 7, and weighs 0.5.
@pytest.mark.parametrize(
    ("target", "prediction_loss", "gradient"),
    [
        # the copy's weight is set to 5, so the targets are 15, 20 and the errors -10, -14. d(prediction)/dw is 1.5, so
        # the gradient is the mean of 2 * -10 * 1.5 and 2 * -14 * 1.5, plus 0.5 * 1.5 from the penalty.
        pytest.param(targets.EMA, 148.0, -35.25, id="ema"),
        # the targets are 6, 8 and the errors -1, -2.
        pytest.param(targets.STOPGRAD, 2.5, -3.75, id="stopgrad"),
        # the same, but d(error)/dw is now 1.5 - 3 and 1.5 - 4.
        pytest.param(targets.BACKPROP, 2.5, 7.25, id="backprop"),
    ],
)
def test_the_loss_and_its_gradient_are_those_worked_out_by_hand(
    target: targets.Target, prediction_loss: float, gradient: float
) -> None:
    model = example.Model(
        Scale(),
        MeanPlusPosition(),
        losses.mse,
        target,
        regularizer=lambda embeddings, step: embeddings.mean() + step,
        regularizer_weight=0.5,
        target_normalization=targets.unchanged,
    )
    if target.copies:
        nn.init.constant_(model.target_encoder.weight, 5.0)  # type: ignore[arg-type]
    inputs = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])
    mask = Mask(torch.tensor([[0, 1]]), [torch.tensor([[2]]), torch.tensor([[3]])])

    terms = model(inputs, [mask], step=7)
    terms["loss"].backward()

    values = {name: term.item() for name, term in terms.items()}
    assert values == {"loss": prediction_loss + 5, "prediction_loss": prediction_loss, "regularizer_loss": 10}
    assert model.context_encoder.weight.grad.item() == gradient  # type: ignore[union-attr, operator]
    assert not target.copies or model.target_encoder.weight.grad is None  # type: ignore[union-attr]


def test_the_loss_is_the_one_i_jepa_and_v_jepa_train_on() -> None:
    torch.manual_seed(0)
    encoder = VisionTransformer(image_size=8, patch_size=2, embedding_dimension=12, depth=1, num_heads=1)
    predictor = TransformerPredictor(4, embedding_dimension=12, dimension=12, depth=1, num_heads=1, num_mask_tokens=2)
    masks = [
        Mask(
            torch.tensor([[0, 1, 4], [10, 11, 14]]), [torch.tensor([[2, 3], [8, 9]]), torch.tensor([[12, 13], [6, 7]])]
        ),
        Mask(torch.tensor([[5, 6], [0, 3]]), [torch.tensor([[9], [2]]), torch.tensor([[15], [1]])]),
    ]
    inputs = torch.randn(2, 3, 8, 8)

    written_out, shared = (
        method(encoder, predictor, losses.smooth_l1, regularizer=lambda x, step: x.square().mean())(inputs, masks)
        for method in (example.Model, JEPA)
    )

    assert written_out.keys() == shared.keys()
    for name, value in shared.items():
        torch.testing.assert_close(written_out[name], value)


def test_training_moves_the_target_encoder_by_the_momentum_after_every_step(tmp_path: pathlib.Path) -> None:
    settings = {
        "runtime": {"device": "cpu"},
        "run": {"dir": str(tmp_path)},
        "data": {"batch_size": 512},  # all of the fake images, so that a snapshot is taken after each step
        "model": TINY_IMAGE_MODEL,
        "optimization": {"epochs": 2, "ema": [0.9, 0.9]},
        "logging": {"snapshot_every": 1},
    }
    config = load_config(CONFIG, as_overrides(settings))
    run.seed_everything(config["run"]["seed"])
    start, *_ = example.build(config, torch.device("cpu"))

    example.train(config)

    snapshots = [torch.load(path)["model"] for path in sorted((tmp_path / "example_fake/snapshots").glob("*.pt"))]
    assert len(snapshots) == 2
    for name, weight in start.context_encoder.named_parameters():
        first, second = (saved[f"context_encoder.{name}"] for saved in snapshots)
        assert not torch.equal(first, second)
        after_one = 0.9 * weight.detach() + 0.1 * first
        after_two = 0.9 * after_one + 0.1 * second
        torch.testing.assert_close(snapshots[0][f"target_encoder.{name}"], after_one)
        torch.testing.assert_close(snapshots[1][f"target_encoder.{name}"], after_two)
