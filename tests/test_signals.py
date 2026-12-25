"""The training signals: each against values worked out by hand, and against a separate computation on tiny models."""

import pathlib
from collections.abc import Callable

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
