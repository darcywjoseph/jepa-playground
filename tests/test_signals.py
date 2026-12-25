"""The training signals: each against values worked out by hand, and against a separate computation on tiny models."""

import copy
import json
import pathlib
import random
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from jepa_playground import losses, run, runtime, targets, training, variants
from jepa_playground.encoder import gather_tokens
from jepa_playground.envs import toy_world
from jepa_playground.eval import diagnostics
from jepa_playground.predictor import Positions
from jepa_playground.variants.lejepa.model import LeJEPA
from jepa_playground.variants.lewm import train as lewm_train
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa2 import train_ac
from jepa_playground.variants.vjepa2.model_ac import VJEPA2AC
from jepa_playground.views import Mask
from tests.conftest import assert_each_action_matters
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


def test_the_gradient_norms_of_the_terms_of_a_loss_worked_out_by_hand() -> None:
    encoder, predictor = Holds([1, 2], [3]), Holds([4], [5])
    unused = {"accuracy": torch.tensor(0.5), "elsewhere": Holds([1], [1]).first.sum()}
    prediction = (
        (encoder.first * torch.tensor([3.0, 4.0])).sum() + 12 * encoder.second.sum() + 2 * predictor.first.sum()
    )
    penalty = encoder.first.square().sum()  # its gradient is 2 and 4

    norms = diagnostics.loss_term_gradient_norms(
        prediction + 0.5 * penalty,
        {"prediction_loss": prediction, "regularizer_loss": penalty, **unused},
        {"encoder": encoder, "predictor": predictor, "projector": nn.Identity()},
    )

    assert norms == pytest.approx(
        {
            "prediction_loss_encoder_grad_norm": 13,  # 9 + 16 + 144 = 169
            "prediction_loss_predictor_grad_norm": 2,
            "regularizer_loss_encoder_grad_norm": 5**0.5,  # half of 2 and 4
        }
    )
    assert encoder.first.grad is None and predictor.first.grad is None


def test_the_blocks_of_a_part_are_those_of_its_module_lists_in_order() -> None:
    first, second = Holds([3], [4]), Holds([5], [12])
    for block in (first, second):
        block.first.grad, block.second.grad = block.first.detach(), block.second.detach()
    encoder = nn.Sequential(nn.Linear(2, 2), nn.ModuleList([first, second]))

    norms = diagnostics.gradient_norms(diagnostics.blocks({"encoder": encoder, "head": nn.Linear(2, 2)}))

    assert norms == {"encoder_block_0_grad_norm": 5.0, "encoder_block_1_grad_norm": 13.0}


def test_the_distance_of_two_sets_of_weights_is_relative_to_the_size_of_the_first() -> None:
    # they are 3 and 4 apart, 5 together, and the first set has norm 10.
    assert diagnostics.relative_distance(Holds([6, 0], [8]), Holds([3, 0], [4])) == pytest.approx(0.5)


def test_the_target_metrics_worked_out_by_hand() -> None:
    target = torch.tensor([[[3.0, 4.0]], [[0.0, 0.0]]])  # norms 5 and 0

    def mse(prediction: torch.Tensor, wanted: torch.Tensor) -> torch.Tensor:
        return (prediction - wanted).square().mean()

    plain = diagnostics.target_metrics(losses.Comparison(target, None, lambda guess: mse(guess, target)))
    doubled = diagnostics.target_metrics(losses.Comparison(target, 2 * target, lambda guess: mse(guess, 2 * target)))

    # the mean target is (1.5, 2), which misses every number by 1.5 or 2. Doubled targets are missed by 3 or 4.
    assert plain == pytest.approx({"target_norm": 2.5, "mean_target_loss": 3.125})
    assert doubled == pytest.approx({"target_norm": 2.5, "normalized_target_norm": 5.0, "mean_target_loss": 12.5})


def test_the_mean_target_of_a_masked_method_is_scored_only_where_the_loss_looks() -> None:
    model = tiny_ijepa(prediction_loss=losses.mse, target_normalization=targets.unchanged)
    # token 0 is 0 and 2, so its mean misses by 1. Token 1 is 5 and 11 and misses by 3, token 2 by 100.
    embeddings = torch.tensor([[[0.0], [5.0], [0.0]], [[2.0], [11.0], [200.0]]])

    def loss_at(*target_idxs: list[list[int]]) -> float:
        model.keep_comparison(embeddings, embeddings, [Mask(torch.empty(0), list(map(torch.tensor, target_idxs)))])
        return diagnostics.target_metrics(model.comparison)["mean_target_loss"]

    assert loss_at([[0], [0]]) == 1
    assert loss_at([[0], [1]]) == 5  # each input is asked for its own positions: 1 and 9
    assert loss_at([[0], [0]], [[1], [1]]) == 5


def test_lejepa_compares_the_mean_of_an_images_views_with_the_mean_over_images() -> None:
    model = LeJEPA(nn.Identity(), 1, num_views=2, head_dimension=1, projector_dimension=1, regularizer=None)
    model.add_module("head", nn.Identity())
    model.add_module("projector", nn.Identity())

    terms = model(torch.tensor([0.0, 2.0, 4.0, 6.0]).view(4, 1, 1))  # two views each of two images

    # the images' means are 1 and 5. Each view misses its own by 1, and the mean of both, 3, misses them by 2.
    assert terms["loss"].item() == 1
    assert diagnostics.target_metrics(model.comparison) == {"target_norm": 3.0, "mean_target_loss": 4.0}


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


TERMS = {
    "ijepa": ("prediction_loss", "regularizer_loss"),
    "vjepa": ("prediction_loss", "regularizer_loss"),
    "vjepa2": ("prediction_loss", "regularizer_loss"),
    "lejepa": ("prediction_loss", "regularizer_loss"),
    "lewm": ("prediction_loss", "regularizer_loss"),
    "vjepa2_ac": ("teacher_loss", "rollout_loss"),
}


def training_state(model: nn.Module, optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    """Returns a copy of all that a training step reads besides its batch, and of the gradients."""

    tensors = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    return {
        **{name: tensor.detach().clone() for name, tensor in tensors.items()},
        **{f"{name}.grad": p.grad.clone() for name, p in model.named_parameters() if p.grad is not None},
        **{
            f"optimizer.{index}.{name}": torch.as_tensor(value).clone()
            for index, values in optimizer.state_dict()["state"].items()
            for name, value in values.items()
        },
        "requires_grad": {name: tensor.requires_grad for name, tensor in tensors.items()},
        "training": {name: module.training for name, module in model.named_modules()},
        "param_groups": optimizer.state_dict()["param_groups"],
        "autograd": (torch.is_grad_enabled(), torch.is_inference_mode_enabled(), torch.is_anomaly_enabled()),
        "autocast": torch.is_autocast_enabled("cpu"),
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "numpy_rng": [np.asarray(part).tolist() for part in np.random.get_state()],
    }


def differences(state: dict[str, Any], other: dict[str, Any]) -> list[str]:
    """Returns the names under which two training states are not the same to the last bit."""

    def same(value: Any, its: Any) -> bool:
        return torch.equal(value, its) if isinstance(value, torch.Tensor) else value == its

    shared = state.keys() & other.keys()
    return sorted((state.keys() ^ other.keys()) | {name for name in shared if not same(state[name], other[name])})


def gradient(state: dict[str, Any]) -> torch.Tensor:
    return torch.cat([value.flatten() for name, value in state.items() if name.endswith(".grad")])


@pytest.mark.parametrize(
    ("variant", "phase", "compiled"),
    [*((*case, False) for case in RUNS), *((name, None, True) for name in ("ijepa", "lejepa", "lewm", "vjepa2_ac"))],
)
def test_full_diagnostics_split_the_gradient_by_term_and_by_block_and_leave_the_step_as_it_is(
    variant: str, phase: str | None, compiled: bool, tmp_path: pathlib.Path
) -> None:
    settings = runtime.setup(CPU, {"device": "cpu", "amp": "none", "compile": compiled})
    if compiled and not settings.compile:
        pytest.skip("torch.compile does not work here")

    def built() -> tuple[Any, Any, Any]:
        config = tiny_config(variant, tmp_path / "no-data")
        if variant != "vjepa2_ac":
            config["loss"].update(regularizer="sigreg", regularizer_weight=0.3)
        torch.manual_seed(0)
        model, optimizer, loader, *_ = variants.method(config).build(config, CPU, phase)
        training.set_lr_and_weight_decay(optimizer, 1e-3, 0.0)
        return model, optimizer, next(iter(loader))

    step = variants.METHODS[variant].training_step
    weights = dict(zip(TERMS[variant], (1.0, 1.0 if variant == "vjepa2_ac" else 0.3), strict=True))
    expected: dict[str, float] = {}
    for term, weight in weights.items():
        model, _, batch = built()
        torch.manual_seed(1)
        (weight * step(model, batch, 0)[term]).backward()
        parts = model.trained_parts().items()
        reached = {name: [p.grad for p in part.parameters() if p.grad is not None] for name, part in parts}
        expected |= {
            f"{term}_{name}_grad_norm": sum(grad.square().sum().item() for grad in grads) ** 0.5
            for name, grads in reached.items()
            if grads
        }

    before, after, found, ran_compiled = [], [], [], []
    is_compiling = torch.compile(torch.compiler.is_compiling, backend="eager") if compiled else lambda: False
    for full in (False, True):
        model, optimizer, batch = built()
        runtime.compile_modules(settings, *model.children())

        def recorded_step(*args: Any, trained: tuple[Any, Any] = (model, optimizer)) -> dict[str, torch.Tensor]:
            before.append(training_state(*trained))
            ran_compiled.append(is_compiling())
            return step(*args)

        signals: dict[str, float] = {}
        torch.manual_seed(1)
        training.optimize(model, optimizer, recorded_step, batch, 0, CPU, settings, None, signals, full)
        after.append(training_state(model, optimizer))
        found.append(signals)

    basic, more = found
    split = {name: more[name] for name in more.keys() - basic.keys()}
    by_term = {name: split.pop(name) for name in list(split) if name.startswith(TERMS[variant])}
    assert by_term == pytest.approx(expected, rel=1e-4)
    assert split and all("_block_" in name for name in split)
    for part in model.trained_parts():
        inside = [value for name, value in split.items() if name.startswith(f"{part}_block_")]
        assert sum(value**2 for value in inside) <= more.get(f"{part}_grad_norm", 0) ** 2 * (1 + 1e-5)

    # basic's forward pass, then those of full, which for a compiled model takes an uncompiled one before the step's.
    assert ran_compiled == ([True, False, True] if compiled else [False, False])
    assert [differences(before[0], state) for state in before[1:]] == [[]] * (len(before) - 1)
    if compiled:
        # the same compiled step may round differently from run to run. Other thread counts and graphs moved the
        # gradient by up to 3e-6 of its norm. The weights are not compared: AdamW's first step has the size of the
        # learning rate even where the gradient is only rounding error.
        assert {name: more[name] for name in basic} == pytest.approx(basic, rel=1e-4)
        assert (gradient(after[1]) - gradient(after[0])).norm() <= 1e-4 * gradient(after[0]).norm()
        assert torch.equal(after[0]["torch_rng"], after[1]["torch_rng"])
    else:
        assert {name: more[name] for name in basic} == basic
        assert differences(*after) == []


@pytest.mark.parametrize(("variant", "phase"), RUNS)
def test_full_diagnostics_measure_the_gradient_before_it_is_clipped(
    variant: str, phase: str | None, tmp_path: pathlib.Path
) -> None:
    unclipped: dict[str, float] = {}
    clipped: dict[str, float] = {}
    for clip, signals in ((None, unclipped), (1e-3, clipped)):
        model, optimizer, batch = build(variant, phase, tmp_path)
        torch.manual_seed(1)
        step = variants.METHODS[variant].training_step
        training.optimize(model, optimizer, step, batch, 0, CPU, SETTINGS, clip, signals, full=True)

    assert any("_block_" in name for name in clipped)
    assert max(value for name, value in clipped.items() if name.endswith("_grad_norm")) > 1e-3
    assert clipped == unclipped


def answer_with(model: Any, variant: str, mean: torch.Tensor) -> None:
    """Makes model's predictor give mean [1, ..., P], the prediction at every position, whatever it is asked with."""

    def masked(context: torch.Tensor, positions: Positions) -> torch.Tensor:
        return gather_tokens(mean.expand(len(context), -1, -1), positions.target_idx)

    def by_frame(frames: torch.Tensor, *_: torch.Tensor) -> torch.Tensor:
        return mean[:, : frames.size(1)].repeat(len(frames), *[1] * (mean.dim() - 1))

    if variant == "lewm":
        model.predict = by_frame
    else:
        model.predictor.forward = by_frame if variant == "vjepa2_ac" else masked


@pytest.mark.parametrize("prediction", ["mse", "l1", "smooth_l1"])
@pytest.mark.parametrize(("variant", "phase"), [run for run in RUNS if run[0] != "lejepa"])
def test_the_mean_target_loss_is_what_the_method_gives_a_predictor_that_answers_with_the_mean_target(
    variant: str, phase: str | None, prediction: str, tmp_path: pathlib.Path
) -> None:
    model, _, batch = build(variant, phase, tmp_path)
    if variant != "lewm":  # its squared error is fixed
        model.prediction_loss = getattr(losses, prediction)
    model.eval()  # so the target is the one `encode` gives here
    inputs = batch[0]
    with torch.no_grad():
        tokens = model.encode(inputs)
        if variant not in ("lewm", "vjepa2_ac"):
            tokens = nn.functional.layer_norm(tokens, tokens.shape[-1:])
    target = tokens[:, 1:] if variant in ("lewm", "vjepa2_ac") else tokens
    step = variants.METHODS[variant].training_step

    step(model, batch, 0)
    signals = diagnostics.target_metrics(model.comparison)
    answer_with(model, variant, target.mean(dim=0, keepdim=True))
    terms = step(model, batch, 0)

    assert signals["mean_target_loss"] == pytest.approx(terms.get("prediction_loss", terms["loss"]).item(), rel=1e-5)
    norm = signals.get("normalized_target_norm", signals["target_norm"])
    assert norm == pytest.approx(target.square().sum(-1).sqrt().mean().item(), rel=1e-5)


@pytest.mark.parametrize(("variant", "phase"), RUNS)
def test_mixed_precision_hands_the_diagnostics_float32_targets(
    variant: str, phase: str | None, tmp_path: pathlib.Path
) -> None:
    model, _, batch = build(variant, phase, tmp_path)

    with torch.autocast("cpu", torch.bfloat16):
        variants.METHODS[variant].training_step(model, batch, 0)

    # a loss of a float32 prediction and a bfloat16 target aborts the process on MPS.
    assert model.comparison.target.dtype == model.comparison.compared.dtype == torch.float32


def test_the_mean_target_loss_of_the_action_conditioned_vjepa2_worked_out_by_hand() -> None:
    model = VJEPA2AC(Raw(), nn.Module(), toy_world.step, 1, losses.l1)  # type: ignore[arg-type]
    model.predictor.forward = lambda context, positions, conditioning: context  # type: ignore[method-assign]
    up, down = [1.0, -1.0], [-1.0, 1.0]  # layer norm keeps both
    first = [3.0, -3.0]  # is never predicted, so its norm must not count
    # frame 1 differs between the two episodes and frame 2 does not.
    frames = torch.tensor([[first, up, up], [first, down, up]]).view(2, 3, 1, 1, 2)

    train_ac.training_step(model, (frames, torch.zeros(2, 3, 2), torch.zeros(2, 2, 2)), 0)
    signals = diagnostics.target_metrics(model.comparison)

    # frame 1's mean is (0, 0), which layer norm leaves at 0 and misses by 1. Frame 2 is met. The teacher-forced term
    # averages both, 0.5, and the rollout of one step sees frame 1 alone, 1.
    assert signals["mean_target_loss"] == pytest.approx(1.5, abs=1e-4)
    assert signals["target_norm"] == pytest.approx(2**0.5)


class Raw(nn.Module):
    """An encoder whose one token is the frame's numbers."""

    input_size = (1, 2)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return frames.flatten(1).unsqueeze(1)


def test_the_target_encoder_closes_the_same_share_of_its_distance_at_every_ema_step() -> None:
    model = tiny_ijepa()
    start = diagnostics.relative_distance(model.context_encoder, model.target_encoder)
    with torch.no_grad():
        for parameter in model.context_encoder.parameters():
            parameter.add_(torch.randn_like(parameter))
    apart = diagnostics.relative_distance(model.context_encoder, model.target_encoder)

    for _ in range(7):
        model.update_target_encoder(0.8)

    assert start == 0 < apart
    after = diagnostics.relative_distance(model.context_encoder, model.target_encoder)
    assert after == pytest.approx(0.8**7 * apart, rel=1e-4)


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
        made: torch.Tensor = model.predictor(context, Positions(context_idx[: len(images)], target_idx[: len(images)]))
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


@pytest.mark.parametrize(("variant", "num_masks"), [("ijepa", 1), ("vjepa", 2)])
def test_every_held_out_input_gets_the_same_masks_and_drawing_them_leaves_the_random_stream_alone(
    variant: str, num_masks: int, tmp_path: pathlib.Path
) -> None:
    config = tiny_config(variant, tmp_path / "no-data")
    loader = variants.method(config).build(config, CPU, None)[2]
    inputs = torch.stack([loader.dataset[index][0] for index in range(3)])
    before = torch.get_rng_state()

    masks = training.held_out_masks(loader, inputs)

    assert torch.equal(torch.get_rng_state(), before)
    assert len(masks) == 2 * num_masks
    assert all(len(idx) == 3 and len(idx.unique(dim=0)) == 1 for idx in masks)
    for context_idx, target_idx in zip(masks[::2], masks[1::2], strict=True):
        assert not set(context_idx[0].tolist()) & set(target_idx[0].tolist())
    assert all(map(torch.equal, training.held_out_masks(loader, inputs), masks))


def test_a_vjepa_run_logs_the_collapse_of_its_predictions_for_all_masks_together(tmp_path: pathlib.Path) -> None:
    config = tiny_config("vjepa", tmp_path / "no-data")
    config["optimization"].update(max_steps=2, start_lr=1e-2, lr=1e-2)
    model = vjepa_train.train(config)
    loader = vjepa_train.build(config, CPU)[2]
    videos = training.held_out_inputs(config, vjepa_train.load_split, 384)

    small, small_target, large, large_target = training.held_out_masks(loader, videos)
    with torch.no_grad(), diagnostics.eval_mode(model):
        made = [
            model.predictor(
                model.context_encoder(videos, keep_idx=context_idx), Positions(context_idx, target_idx, mask_index)
            )
            for mask_index, (context_idx, target_idx) in enumerate([(small, small_target), (large, large_target)])
        ]
    pooled = torch.cat(made, dim=1).mean(dim=1)

    logged = records(config)[-1]
    assert logged["prediction_feature_std"] == pytest.approx(pooled.std(dim=0).mean().item(), rel=1e-4)
    assert logged["prediction_rankme"] == pytest.approx(diagnostics.effective_rank(pooled), rel=1e-4)


def records(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Returns what a run's diagnostics logged, one record for each reading."""

    lines = (run.run_dir(config) / "metrics.jsonl").read_text().splitlines()
    return [record for record in map(json.loads, lines) if "rankme" in record]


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


def test_vjepa2_ac_encodes_its_held_out_frames_once_in_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tiny_config("vjepa2_ac", tmp_path / "no-data")
    config["optimization"].update(max_steps=3)
    config["logging"]["diagnostics_every"] = 1
    encode, encoded = VJEPA2AC.encode, []

    def counted(model: VJEPA2AC, frames: torch.Tensor) -> torch.Tensor:
        encoded.append(len(frames))
        return encode(model, frames)

    monkeypatch.setattr(VJEPA2AC, "encode", counted)
    train_ac.train(config)

    readings = records(config)
    assert len(readings) == 3 and sum(encoded) == 2 * config["model"]["embedding_dimension"] + train_ac.ACTION_WINDOWS
    assert len({reading["rankme"] for reading in readings}) == 1
    assert len({reading["prediction_rankme"] for reading in readings}) == 3  # the predictor trains


@pytest.mark.parametrize("variant", ["ijepa", "vjepa"])
def test_a_run_logs_how_far_its_target_encoder_is_once_the_step_has_moved_it(
    variant: str, tmp_path: pathlib.Path
) -> None:
    config = tiny_config(variant, tmp_path / "no-data")
    config["optimization"].update(max_steps=3, start_lr=1e-2, lr=1e-2, ema=[0.5, 0.5])

    model: Any = variants.METHODS[variant].train(config)  # type: ignore[misc]

    trained, copied = (
        torch.cat([weight.detach().flatten() for weight in encoder.parameters()])
        for encoder in (model.context_encoder, model.target_encoder)
    )
    expected = ((trained - copied).square().sum() / trained.square().sum()).sqrt().item()
    assert records(config)[-1]["target_encoder_distance"] == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize(("variant", "phase"), [run for run in RUNS if run[0] != "lejepa"])
def test_the_predictions_the_diagnostics_measure_are_the_ones_the_loss_is_taken_of(
    variant: str, phase: str | None, tmp_path: pathlib.Path
) -> None:
    model, _, batch = build(variant, phase, tmp_path)
    model.eval()
    with torch.no_grad():
        # at the start the mask tokens are 0 and an action changes nothing in LeWM.
        for parameter in model.parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))
        terms = variants.METHODS[variant].training_step(model, batch, 0)
        inputs = batch[0]
        tokens = model.encode(inputs)

        if variant == "lewm":
            history = model.history_size
            assert_each_action_matters(
                lambda taken: model.representations(inputs[:, :history], taken)["prediction_"], batch[1][:, :history]
            )
            made = model.representations(inputs[:, :history], batch[1][:, :history])["prediction_"]
            loss, wanted = (made - tokens[:, 1:]).square().mean(), terms["prediction_loss"]
        elif variant == "vjepa2_ac":
            _, states, actions = batch
            assert_each_action_matters(
                lambda taken: model.representations(tokens[:, :-1], taken, states[:, :-1])["prediction_"], actions
            )
            made = model.representations(tokens[:, :-1], actions, states[:, :-1])["prediction_"]
            loss, wanted = (made - tokens[:, 1:]).abs().mean(), terms["teacher_loss"]
        else:
            target_idxs = [idx for mask in batch.masks for idx in mask.target_idxs]
            masks = [
                idx for mask in batch.masks for target_idx in mask.target_idxs for idx in (mask.context_idx, target_idx)
            ]
            made = model.representations(inputs, *masks)["prediction_"].split([idx.size(1) for idx in target_idxs], 1)
            target = nn.functional.layer_norm(tokens, tokens.shape[-1:])
            errors = [
                model.prediction_loss(prediction, gather_tokens(target, idx))
                for prediction, idx in zip(made, target_idxs, strict=True)
            ]
            loss, wanted = torch.stack(errors).mean(), terms["loss"]

    assert loss.item() == pytest.approx(wanted.item(), rel=1e-5)


def test_vjepa2_ac_measures_its_predictions_with_the_actions_that_lead_from_each_held_out_frame_to_the_next(
    tmp_path: pathlib.Path,
) -> None:
    config = tiny_config("vjepa2_ac", tmp_path / "no-data")
    config["data"].update(held_out_episodes=2, held_out_frames=5)
    dataset = train_ac.build(config, CPU)[2].dataset

    frames, actions, states = train_ac.held_out_frames(config, dataset, 10)  # type: ignore[arg-type]

    assert len(frames) == len(actions) == len(states) == 10
    for episode in (slice(0, 5), slice(5, 10)):
        moves, places = actions[episode], states[episode]
        assert torch.allclose(toy_world.step(places[:-1], moves[:-1]), places[1:])
        assert not torch.allclose(places[:-1], places[1:])
        assert (moves[-1] == 0).all()
