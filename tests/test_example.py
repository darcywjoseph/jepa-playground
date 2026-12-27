"""The loss, gradients and target encoder of the example method, against numbers worked out by hand."""

import copy
import pathlib
from typing import Any

import pytest
import torch
from torch import nn

from jepa_playground import losses, run, targets, variants
from jepa_playground.config import load_config
from jepa_playground.encoder import VisionTransformer, gather_tokens
from jepa_playground.eval import diagnostics
from jepa_playground.example import train as example
from jepa_playground.jepa import JEPA
from jepa_playground.predictor import Positions, TransformerPredictor
from jepa_playground.views import Batch, Mask
from tests.conftest import TINY_IMAGE_MODEL, as_overrides, randomise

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

    terms = example.training_step(model, Batch(inputs, None, [mask]), step=7)
    terms["loss"].backward()

    values = {name: term.item() for name, term in terms.items()}
    assert values == {"loss": prediction_loss + 5, "prediction_loss": prediction_loss, "regularizer_loss": 10}
    assert model.context_encoder.weight.grad.item() == gradient  # type: ignore[union-attr, operator]
    assert not target.copies or model.target_encoder.weight.grad is None  # type: ignore[union-attr]


def tiny(method: type[JEPA], **parts: Any) -> Any:
    """Returns a model of 4 x 4 tokens, with the same weights at every call and away from where they start."""

    torch.manual_seed(0)
    encoder = VisionTransformer(image_size=8, patch_size=2, embedding_dimension=12, depth=1, num_heads=1)
    predictor = TransformerPredictor(4, embedding_dimension=12, dimension=12, depth=1, num_heads=1, num_mask_tokens=2)
    # a new encoder's tokens are already normalised.
    randomise(encoder)
    randomise(predictor)
    options = {"prediction_loss": losses.smooth_l1, "regularizer": lambda x, step: x.square().mean(), **parts}
    return method(encoder, predictor, regularizer_weight=0.5, **options)


@pytest.mark.parametrize(
    "parts",
    [
        pytest.param({}, id="as-shipped"),
        pytest.param({"projector": nn.Linear(12, 12)}, id="projector"),
        pytest.param({"target": targets.BACKPROP, "regularize_target": True}, id="regularised-target"),
    ],
)
def test_every_option_of_the_model_gives_the_step_i_jepa_and_v_jepa_take(parts: dict[str, Any]) -> None:
    masks = [
        Mask(
            torch.tensor([[0, 1, 4], [10, 11, 14]]), [torch.tensor([[2, 3], [8, 9]]), torch.tensor([[12, 13], [6, 7]])]
        ),
        Mask(torch.tensor([[5, 6], [0, 3]]), [torch.tensor([[9], [2]]), torch.tensor([[15], [1]])]),
    ]
    written_out, shared = (tiny(method, **copy.deepcopy(parts)) for method in (example.Model, JEPA))
    inputs = torch.randn(2, 3, 8, 8)

    terms, expected = written_out(inputs, masks), shared(inputs, masks)
    terms["loss"].backward()
    expected["loss"].backward()

    torch.testing.assert_close(terms, expected)
    torch.testing.assert_close(
        {name: weight.grad for name, weight in written_out.named_parameters() if weight.requires_grad},
        {name: weight.grad for name, weight in shared.named_parameters() if weight.requires_grad},
    )
    torch.testing.assert_close(
        diagnostics.target_metrics(written_out.comparison), diagnostics.target_metrics(shared.comparison)
    )


def test_the_same_settings_build_what_i_jepa_trains() -> None:
    settings = {
        "runtime": {"device": "cpu"},
        "data": {"batch_size": 16, "num_workers": 0, "fake_data": True},
        "model": {**TINY_IMAGE_MODEL, "projector": "mlp", "projector_hidden": [20], "projector_dimension": 24},
        "loss": {
            "target": "backprop",
            "regularizer": "sigreg",
            "regularizer_input": "context_and_target",
            "regularizer_weight": 0.005,
        },
    }
    batches, steps, gradients = [], [], []
    for path in (CONFIG, "ijepa/cifar10_IJEPA"):
        config = load_config(path, as_overrides(settings))
        method = variants.method(config)
        run.seed_everything(0)
        model, optimizer, loader, *_ = method.build(config, torch.device("cpu"), None)
        batches.append(next(iter(loader)))
        terms = method.training_step(model, batches[-1], 3)
        terms["loss"].backward()
        steps.append(terms)
        gradients.append([weight.grad for group in optimizer.param_groups for weight in group["params"]])

    assert torch.equal(batches[0].inputs, batches[1].inputs), "the images, augmented as the config says"
    torch.testing.assert_close(*steps)
    torch.testing.assert_close(*gradients)


@pytest.mark.parametrize(
    ("override", "error"),
    [
        ("data.dataset=mnist", "data.dataset is 'mnist'"),
        ("model.predictor=none", "model.predictor is 'none', which reads no positions"),
        ("loss.regularizer_input=context_and_target", "which needs loss.target=backprop"),
    ],
)
def test_a_setting_that_cannot_work_is_refused(override: str, error: str) -> None:
    config = load_config(CONFIG, [override])

    with pytest.raises(ValueError, match=error):
        variants.method(config).check(config)


CALL = "self.predictor(context, positions)"
SCORE = "self.prediction_loss(prediction, target)"
COSINE = "1 - torch.cosine_similarity(prediction, target, dim=-1).mean()"
POOLED = "self.predictor(context.mean(1, keepdim=True), Positions(positions.context_idx[:, :1], *positions[1:]))"
APPEND = "                prediction_losses.append("
RETURN = "return losses.combine(prediction_losses, penalties, self.regularizer_weight)"
SPREAD = f"""terms = {RETURN.removeprefix("return ")}
        return {{**terms, "loss": terms["loss"] + torch.stack(spreads).mean()}}"""


@pytest.mark.parametrize(
    "edits",
    [
        pytest.param({}, id="as-shipped"),
        pytest.param({SCORE: COSINE}, id="cosine-loss"),
        pytest.param({CALL: POOLED}, id="mean-pooled-context"),
        pytest.param(
            {
                "prediction_losses, penalties = [], []": "prediction_losses, penalties, spreads = [], [], []",
                APPEND: f"                spreads.append(torch.relu(1 - prediction.std(dim=0)).mean())\n{APPEND}",
                RETURN: SPREAD,
            },
            id="variance-term-on-the-predictions",
        ),
    ],
)
def test_the_diagnostics_of_an_edited_copy_measure_what_its_step_computes(
    edits: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    source = pathlib.Path(example.__file__).read_text()
    for old, new in edits.items():
        assert source.count(old) == 1
        source = source.replace(old, new)
    monkeypatch.setattr(variants, "METHODS", {})  # the copy registers itself
    edited: dict[str, Any] = {"__name__": "edited"}
    exec(source, edited)
    images = torch.randn(3, 3, 8, 8)
    context_idx, target_idxs = torch.tensor([[0, 1, 4]] * 3), [torch.tensor([idx] * 3) for idx in ([2, 3], [12, 13])]
    masks = [Mask(context_idx, target_idxs)]

    model, shipped = tiny(edited["Model"]), tiny(example.Model)
    step, shipped_step = model(images, masks), shipped(images, masks)
    made = [model.representations(images, context_idx, target_idx)["prediction_"] for target_idx in target_idxs]

    # the loss reads the predictions at their positions among the image's 16 tokens.
    everywhere = torch.zeros(3, 16, 12)
    everywhere[:, [2, 3, 12, 13]] = torch.cat(made, dim=1)
    assert model.comparison.prediction_loss(everywhere).item() == pytest.approx(step["prediction_loss"].item())
    assert (step["loss"].item() == shipped_step["loss"].item()) == (not edits)


def test_training_moves_the_target_encoder_by_the_momentum_after_every_step(tmp_path: pathlib.Path) -> None:
    settings = {
        "runtime": {"device": "cpu"},
        "run": {"dir": str(tmp_path)},
        "data": {"batch_size": 512},  # all of the fake images, so that a snapshot is taken after each step
        "model": TINY_IMAGE_MODEL,
        "optimization": {"epochs": 2, "ema": [0.9, 0.5]},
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
        after_two = 0.7 * after_one + 0.3 * second  # halfway from 0.9 to 0.5
        torch.testing.assert_close(snapshots[0][f"target_encoder.{name}"], after_one)
        torch.testing.assert_close(snapshots[1][f"target_encoder.{name}"], after_two)
