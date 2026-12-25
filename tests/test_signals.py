"""The training signals: each against values worked out by hand, and against a separate computation on tiny models."""

import copy
import pathlib
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import nn

from jepa_playground import runtime, targets, training, variants
from jepa_playground.eval import diagnostics
from jepa_playground.variants.lewm import train as lewm_train
from tests.test_bench import RUNS, tiny_config
from tests.test_losses import tiny_ijepa

CPU = torch.device("cpu")
SETTINGS = runtime.setup(CPU, {"device": "cpu", "amp": "none", "compile": False})


class Holds(nn.Module):
    """Two weights of given values, and the gradients set on them."""

    def __init__(self, first: list[float], second: list[float]) -> None:
        super().__init__()
        self.first, self.second = (nn.Parameter(torch.tensor(values).float()) for values in (first, second))


def test_a_parts_gradient_norm_is_over_all_its_weights_together_and_a_part_that_does_not_train_has_none() -> None:
    trained, untouched, frozen = Holds([0, 0], [0]), Holds([1], [1]), Holds([1], [1]).requires_grad_(False)
    trained.first.grad, trained.second.grad = torch.tensor([2.0, 3.0]), torch.tensor([6.0])

    norms = diagnostics.gradient_norms(
        {"encoder": trained, "predictor": untouched, "projector": nn.Identity(), "linear_head": frozen}
    )

    assert norms == {"encoder_grad_norm": 7.0, "predictor_grad_norm": 0.0}  # 4 + 9 + 36 = 49


def build(variant: str, phase: str | None, tmp_path: pathlib.Path) -> tuple[Any, Any, Any]:
    """Returns the variant's tiny model, its optimiser with a learning rate, and one batch."""

    config = tiny_config(variant, tmp_path / "no-data")
    torch.manual_seed(0)
    model, optimizer, loader, *_ = variants.method(config).build(config, CPU, phase)
    training.set_lr_and_weight_decay(optimizer, 1e-3, 0.0)
    return model, optimizer, next(iter(loader))


@pytest.mark.parametrize("clip", [None, 1e-3])
@pytest.mark.parametrize(("variant", "phase"), RUNS)
def test_the_gradient_norms_are_those_of_the_loss_before_clipping_and_leave_the_step_as_it_is(
    variant: str, phase: str | None, clip: float | None, tmp_path: pathlib.Path
) -> None:
    model, optimizer, batch = build(variant, phase, tmp_path)
    alone = copy.deepcopy(model)
    step = variants.METHODS[variant].training_step
    parts = alone.trained_parts()
    weights = {name: [p for p in part.parameters() if p.requires_grad] for name, part in parts.items()}
    trained = [p for name in weights for p in weights[name]]
    torch.manual_seed(1)
    gradients = iter(torch.autograd.grad(step(alone, batch, 0)["loss"], trained))
    expected = {
        f"{name}_grad_norm": sum(next(gradients).square().sum().item() for _ in part) ** 0.5
        for name, part in weights.items()
        if part
    }

    plain_model, plain_optimizer, _ = build(variant, phase, tmp_path)
    signals: dict[str, float] = {}
    after = []
    for trainee, its_optimizer, asked in ((model, optimizer, signals), (plain_model, plain_optimizer, None)):
        torch.manual_seed(1)
        training.optimize(trainee, its_optimizer, step, batch, 0, CPU, SETTINGS, clip, asked)
        after.append((trainee.state_dict(), torch.get_rng_state()))

    assert {name: value for name, value in signals.items() if name.endswith("_grad_norm")} == pytest.approx(
        expected, rel=1e-4
    )
    # every weight the optimiser moves is in one part, and in one only.
    assert sorted(p.numel() for p in trained) == sorted(p.numel() for g in optimizer.param_groups for p in g["params"])
    (measured, measured_rng), (plain, plain_rng) = after
    assert torch.equal(measured_rng, plain_rng)
    assert measured.keys() == plain.keys() and all(torch.equal(measured[name], plain[name]) for name in plain)


class Gives(nn.Module):
    """A model whose only representation is what function gives."""

    def __init__(self, function: Callable[..., torch.Tensor]) -> None:
        super().__init__()
        self.function = function

    def representations(self, *inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"": self.function(*inputs)}


def test_the_trained_encoder_its_copy_and_the_predictions_are_each_measured_under_their_own_name() -> None:
    model = tiny_ijepa(embedding_dimension=8)
    with torch.no_grad():
        for parameter in model.context_encoder.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))
    images = torch.randn(20, 3, 8, 8)
    context_idx, target_idx = torch.tensor([[0, 3]]).expand(20, -1), torch.tensor([[1, 2]]).expand(20, -1)

    def predict(images: torch.Tensor) -> torch.Tensor:
        context = model.context_encoder(images, keep_idx=context_idx[: len(images)])
        made: torch.Tensor = model.predictor(context, context_idx[: len(images)], target_idx[: len(images)])
        return made

    found = diagnostics.collapse_metrics(model, [images, context_idx, target_idx], 7, CPU)

    sources: dict[str, Callable[..., torch.Tensor]] = {
        "": model.target_encoder,
        "context_encoder_": model.context_encoder,
        "prediction_": predict,
    }
    expected = {
        prefix + name: value
        for prefix, function in sources.items()
        for name, value in diagnostics.collapse_metrics(Gives(function), [images], 7, CPU).items()
    }
    assert found == pytest.approx(expected, rel=1e-5)
    assert len(set(found.values())) == len(found) == 12


@pytest.mark.parametrize("target", [targets.STOPGRAD, targets.BACKPROP])
def test_a_method_with_one_encoder_measures_it_once(target: targets.Target) -> None:
    indices = torch.tensor([[0]]).expand(4, -1)

    made = tiny_ijepa(target=target).representations(torch.randn(4, 3, 8, 8), indices, indices + 1)

    assert made.keys() == {"", "prediction_"}


@pytest.mark.parametrize(("variant", "phase"), [run for run in RUNS if run[0] in ("ijepa", "vjepa")])
def test_every_held_out_input_gets_the_same_mask_and_drawing_it_leaves_the_random_stream_alone(
    variant: str, phase: str | None, tmp_path: pathlib.Path
) -> None:
    config = tiny_config(variant, tmp_path / "no-data")
    loader = variants.method(config).build(config, CPU, phase)[2]
    inputs = torch.stack([loader.dataset[index][0] for index in range(3)])
    before = torch.get_rng_state()

    context_idx, target_idx = training.held_out_mask(loader, inputs)

    assert torch.equal(torch.get_rng_state(), before)
    assert len(context_idx) == len(target_idx) == 3
    assert len(context_idx.unique(dim=0)) == len(target_idx.unique(dim=0)) == 1
    assert not set(context_idx[0].tolist()) & set(target_idx[0].tolist())
    assert all(map(torch.equal, training.held_out_mask(loader, inputs), (context_idx, target_idx)))


def test_lewm_measures_its_predictions_with_the_actions_taken_at_the_held_out_frames(tmp_path: pathlib.Path) -> None:
    config = tiny_config("lewm", tmp_path / "no-data")
    frameskip = config["data"]["frameskip"]
    rows = lewm_train.split(config, lewm_train.all_episodes(config, 1, 1, None))[1]

    frames, actions = lewm_train.held_out_frames(config, len(rows))

    assert frames.shape[:2] == (len(rows), 1) and actions.shape[:2] == (len(rows), 1)
    for index in range(len(rows)):
        assert torch.equal(frames[index, 0], rows[index]["pixels"][0].movedim(-1, 0))
        taken = actions[index, 0].unflatten(0, (frameskip, -1))
        for later in range(frameskip):
            if index + later < len(rows) and rows.episode_ids[index] == rows.episode_ids[index + later]:
                assert torch.equal(taken[later], rows[index + later]["action"][0])
            else:
                assert taken[later].isnan().all()
