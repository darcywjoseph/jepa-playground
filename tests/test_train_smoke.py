"""Smoke tests: each train script and the planner run a few steps of the shipped config on fake data on CPU."""

import contextlib
import dataclasses
import io
import logging
import math
import pathlib
import re
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple

import pytest
import torch
from torch import nn

from jepa_playground import components, run, training, variants
from jepa_playground.eval import diagnostics
from jepa_playground.jepa import JEPA
from jepa_playground.predictor import BlockCausalPredictor
from jepa_playground.variants.ijepa import train as ijepa_train
from jepa_playground.variants.lejepa import train as lejepa_train
from jepa_playground.variants.lewm import train as lewm_train
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa2 import train as vjepa2_train
from jepa_playground.variants.vjepa2 import train_ac
from tests.conftest import IJEPA_CONFIG, TINY_IMAGE_MODEL, VARIANTS, Crash, as_overrides, read_jsonl, shipped_config

STEPS = 5
PHASES = ("pretrain", "cooldown")
State = dict[str, torch.Tensor]

# Two heads of 12 numbers keep every RoPE axis rotating.
TINY_VIDEO_MODEL = {
    "embedding_dimension": 24,
    "depth": 1,
    "num_heads": 2,
    "predictor_dimension": 24,
    "predictor_depth": 1,
    "predictor_num_heads": 2,
}
TINY_LEJEPA_MODEL = {
    "embedding_dimension": 16,
    "depth": 1,
    "num_heads": 2,
    "linear_head_dimension": 24,
    "projector_hidden": [32, 32],
}
AC_EPISODES, AC_BATCH, AC_EPOCHS = 6, 2, 2
AC_CONFIG = "vjepa2/configs/toy_VJEPA2_AC.yaml"
LEJEPA_CONFIG = "lejepa/configs/cifar10_LeJEPA.yaml"
LEWM_CONFIG = "lewm/configs/pusht_LeWM.yaml"
TINY_LEWM_MODEL = {
    "image_size": 28,
    "embedding_dimension": 16,
    "depth": 1,
    "num_heads": 2,
    "projector_hidden": [32],
    "projector_dimension": 16,
    "predictor_depth": 1,
    "predictor_num_heads": 2,
    "predictor_head_dimension": 8,
    "predictor_mlp_dimension": 32,
    "predictor_output_hidden": 32,
}
LEJEPA_IMAGENETTE_CONFIG = "lejepa/configs/imagenette_LeJEPA.yaml"
VJEPA_CONFIG = "vjepa/configs/kinetics400_VJEPA.yaml"
VJEPA2_CONFIG = "vjepa2/configs/kinetics400_VJEPA2.yaml"
RUN_FILES = {"config.yaml", "meta.json", "metrics.jsonl", "ckpt.pt"}
STATISTICS = ("feature_std", "feature_std_min", "rankme", "token_rankme")
COLLAPSE = r"epoch \d+ step (\d+) " + " ".join(rf"{name} (\S+)" for name in STATISTICS) + r"(?: \w+ [-+.\de]+)*$"
MASKED_SIGNALS = {
    *(prefix + name for prefix in ("", "context_encoder_", "prediction_") for name in STATISTICS),
    *("target_encoder_distance", "encoder_grad_norm", "predictor_grad_norm"),
    *("target_norm", "mean_target_loss"),
}
LOSS_TERMS = ("prediction", "regularizer")
ACTION_SIGNALS = {"true_action_loss", "shuffled_action_loss", "rollout_mse_h1", "rollout_mse_h3", "rollout_mse_h5"}
# what each method logs as shipped. The masked ones have a projector only if the config names one.
SIGNALS = {
    "ijepa": MASKED_SIGNALS,
    "vjepa": MASKED_SIGNALS,
    "vjepa2": MASKED_SIGNALS,
    "lejepa": {
        *STATISTICS,
        *("encoder_grad_norm", "linear_head_grad_norm", "projector_grad_norm", "target_norm", "mean_target_loss"),
    },
    "lewm": {
        *(prefix + name for prefix in ("", "prediction_") for name in STATISTICS),
        *("encoder_grad_norm", "projector_grad_norm", "predictor_grad_norm", "target_norm", "mean_target_loss"),
        *ACTION_SIGNALS,
    },
    "vjepa2_ac": {
        *(prefix + name for prefix in ("", "prediction_") for name in STATISTICS),
        *("predictor_grad_norm", "target_norm", "mean_target_loss"),
        *ACTION_SIGNALS,
    },
}


def clone_state(module: nn.Module) -> State:
    return {key: value.detach().clone() for key, value in module.state_dict().items()}


def record_builds(monkeypatch: pytest.MonkeyPatch, module: object, name: str) -> list[tuple[Any, State]]:
    """Wraps module.name so each module it builds is recorded with a copy of its weights at that moment."""

    build: Callable[..., nn.Module] = getattr(module, name)
    built: list[tuple[Any, State]] = []

    def recording_build(*args: Any, **kwargs: Any) -> nn.Module:
        made = build(*args, **kwargs)
        built.append((made, clone_state(made)))
        return made

    monkeypatch.setattr(module, name, recording_build)
    return built


@contextlib.contextmanager
def logged() -> Iterator[io.StringIO]:
    """Collects what is logged at INFO and above while open, one message a line, as a command shows it."""

    output = io.StringIO()
    handler = logging.StreamHandler(output)
    root = logging.getLogger()
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        yield output
    finally:
        root.removeHandler(handler)
        root.setLevel(level)


def run_main(
    monkeypatch: pytest.MonkeyPatch, main: Callable[[], None], relative_path: str, overrides: list[str]
) -> None:
    """Runs a script's main() as `python -m ... <shipped config> <overrides>` would."""

    monkeypatch.setattr(sys, "argv", ["main", str(VARIANTS / relative_path), *overrides])
    main()


def load_checkpoint(path: pathlib.Path, keys: set[str]) -> dict[str, Any]:
    assert path.is_file()
    checkpoint = torch.load(path, map_location="cpu")
    assert set(checkpoint) == keys | {"media_records"}
    return checkpoint


def run_records(
    config: dict[str, Any], files: set[str] = RUN_FILES
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Checks the run directory holds exactly files and returns the metrics of its log steps and its diagnostics."""

    path = run.run_dir(config)
    assert {child.name for child in path.iterdir()} == files
    records = read_jsonl(path / "metrics.jsonl")
    collapse = [record for record in records if "rankme" in record]
    logs = [record for record in records if "rankme" not in record]
    for record in records:
        assert {"step", "epoch"} <= record.keys()
    for record in logs:
        assert "loss" in record
    for record in collapse:
        assert record.keys() - {"phase", "step", "epoch"} == SIGNALS[config["variant"]]
        assert all(isinstance(value, int | float) for key, value in record.items() if key != "phase")
    return logs, collapse


def sub_state(state: State, prefix: str) -> State:
    return {key[len(prefix) :]: value for key, value in state.items() if key.startswith(prefix)}


def same_state(first: State, second: State) -> bool:
    return first.keys() == second.keys() and all(torch.equal(first[key], second[key]) for key in first)


def distance(first: State, second: State) -> float:
    return math.sqrt(sum((first[key] - second[key]).pow(2).sum().item() for key in first))


def assert_finite(module: nn.Module) -> None:
    for name, param in module.named_parameters():
        assert torch.isfinite(param).all(), name


def logged_steps(output: str, pattern: str) -> list[tuple[str, ...]]:
    """Returns the groups of each log line matching pattern; checks steps count up from 0 and numbers are finite."""

    lines = re.findall(pattern, output, re.MULTILINE)
    assert [int(line[0]) for line in lines] == list(range(len(lines)))
    for line in lines:
        assert all(math.isfinite(float(number)) for number in line[1:])
    return lines


def assert_collapse_metrics(records: list[dict[str, Any]], dimension: int) -> None:
    """Checks each record's collapse metrics are finite floats, the smallest std <= the mean and 1 <= ranks <= D."""

    for record in records:
        std, std_min, *ranks = (record[key] for key in ("feature_std", "feature_std_min", "rankme", "token_rankme"))
        assert all(isinstance(value, float) and math.isfinite(value) for value in (std, std_min, *ranks))
        assert std_min <= std
        assert all(1 <= rank <= dimension + 1e-9 for rank in ranks)


def cosine_weight_decay(config: dict[str, Any], total_steps: int) -> list[float]:
    """The weight decay of each of the first STEPS steps: a cosine from weight_decay to final_weight_decay."""

    start, end = config["optimization"]["weight_decay"], config["optimization"]["final_weight_decay"]
    return [end + (start - end) * 0.5 * (1 + math.cos(math.pi * step / total_steps)) for step in range(STEPS)]


def assert_trained_with_ema(model: nn.Module, start: State, end: State) -> None:
    """Checks every trained weight moved from start, and the EMA target moved too but trails the context encoder."""

    names = [name for name, _ in model.named_parameters()]
    for name in names:
        if name.startswith(("context_encoder.", "predictor.")):
            assert not torch.equal(end[name], start[name]), f"{name} did not train"

    for name in (name for name in names if name.startswith("target_encoder.")):
        context_name = name.replace("target_encoder.", "context_encoder.", 1)
        assert not torch.equal(end[name], start[name]), f"{name} was not updated by EMA"
        assert not torch.equal(end[name], end[context_name]), f"{name} does not lag the context encoder"


def test_ijepa_trains_max_steps_and_saves_a_checkpoint_that_loads(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    no_data = tmp_path / "no-data"
    config = shipped_config(
        IJEPA_CONFIG,
        as_overrides(
            {
                "runtime": {"device": "cpu"},
                "data": {"data_dir": str(no_data), "batch_size": 4, "num_workers": 0, "fake_data": True},
                "model": TINY_IMAGE_MODEL,
                "optimization": {"max_steps": STEPS},
                "run": {"dir": str(tmp_path / "runs")},
                "logging": {"log_every": 1, "diagnostics_every": 1},
            }
        ),
    )
    built = record_builds(monkeypatch, ijepa_train, "JEPA")

    caplog.set_level(logging.INFO)

    model = ijepa_train.train(config)

    assert isinstance(model, JEPA)
    assert_finite(model)
    checkpoint = load_checkpoint(run.run_dir(config) / "ckpt.pt", {"model", "optimizer", "epoch", "step", "config"})
    assert checkpoint["epoch"] == 0
    assert checkpoint["config"] == config
    assert same_state(checkpoint["model"], model.state_dict())
    ijepa_train.build_model(config).load_state_dict(checkpoint["model"], strict=True)
    assert_trained_with_ema(model, start=built[0][1], end=checkpoint["model"])
    output = "\n".join(caplog.messages)
    pattern = r"^epoch \d+ step (\d+) loss (\S+) lr (\S+) wd (\S+) prediction_loss (\S+)$"
    assert len(logged_steps(output, pattern)) == STEPS
    assert len(logged_steps(output, "^" + COLLAPSE)) == STEPS
    records, collapse = run_records(config)
    assert [record["step"] for record in collapse] == list(range(STEPS))
    assert [record["step"] for record in records] == list(range(STEPS))
    assert [record["wd"] for record in records] == pytest.approx(cosine_weight_decay(config, STEPS))
    assert_collapse_metrics(collapse, config["model"]["embedding_dimension"])
    assert not no_data.exists()


MASKED_MEDIA = ["masks", "prediction_error", "patch_features", "spectrum"]
FAKE_DATA = {"batch_size": 4, "num_workers": 0, "fake_data": True}
MEDIA_RUNS: dict[str, tuple[Any, str, dict[str, Any], list[str]]] = {
    "ijepa": (
        ijepa_train,
        IJEPA_CONFIG,
        {"data": FAKE_DATA, "model": TINY_IMAGE_MODEL},
        ["masks", "prediction_error", "spectrum", "patch_features"],
    ),
    "vjepa": (
        vjepa_train,
        VJEPA_CONFIG,
        {"data": FAKE_DATA, "model": {"num_frames": 4, **TINY_VIDEO_MODEL}},
        MASKED_MEDIA,
    ),
    "lewm": (lewm_train, LEWM_CONFIG, {"data": FAKE_DATA, "model": TINY_LEWM_MODEL}, ["patch_features", "spectrum"]),
    "vjepa2_ac": (
        train_ac,
        AC_CONFIG,
        {
            "encoder_checkpoint": None,
            "data": {"num_episodes": 6, "batch_size": 2},
            "views": {"num_frames": 6},
            "model": TINY_VIDEO_MODEL,
        },
        ["prediction_error"],
    ),
    "lejepa": (
        lejepa_train,
        LEJEPA_CONFIG,
        {"data": FAKE_DATA, "views": {"num_views": 2}, "model": {**TINY_LEJEPA_MODEL, "depth": 2, "drop_path": 0.5}},
        ["patch_features", "spectrum"],
    ),
}


@pytest.mark.parametrize("variant", MEDIA_RUNS)
def test_a_run_with_media_every_logs_its_images_at_those_steps(variant: str, tmp_path: pathlib.Path) -> None:
    module, config_path, values, kinds = MEDIA_RUNS[variant]
    values = {
        **values,
        "runtime": {"device": "cpu"},
        "optimization": {"max_steps": 3},
        "run": {"dir": str(tmp_path / "runs")},
        "logging": {"media_every": 2},
    }
    config = shipped_config(config_path, as_overrides(values))
    if "data_dir" in config["data"]:
        config["data"]["data_dir"] = str(tmp_path / "no-data")

    model = module.train(config)

    path = run.run_dir(config)
    media = read_jsonl(path / "media.jsonl")
    assert [(record["step"], record["kind"]) for record in media] == [(step, kind) for step in (0, 2) for kind in kinds]
    assert all((path / record["path"]).is_file() for record in media)
    assert not any(part._forward_hooks for part in model.modules())


@pytest.mark.parametrize("variant", MEDIA_RUNS)
def test_how_often_a_run_logs_changes_neither_its_weights_nor_its_images(variant: str, tmp_path: pathlib.Path) -> None:
    module, config_path, values, _ = MEDIA_RUNS[variant]
    trained = {}
    for log_every, diagnostics_every in ((1, 2), (3, 1)):
        common = {
            "runtime": {"device": "cpu"},
            "optimization": {"max_steps": 3},
            "run": {"dir": str(tmp_path / str(log_every))},
            "logging": {"log_every": log_every, "diagnostics_every": diagnostics_every, "media_every": 2},
        }
        config = shipped_config(config_path, as_overrides({**values, **common}))
        weights = clone_state(module.train(config))
        path = run.run_dir(config)
        logs, collapse = run_records(config, RUN_FILES | {"media", "media.jsonl"})
        assert [record["step"] for record in logs] == list(range(0, 3, log_every))
        assert [record["step"] for record in collapse] == list(range(0, 3, diagnostics_every))
        trained[log_every] = weights, {image.relative_to(path): image.read_bytes() for image in path.rglob("*.png")}

    (often, often_images), (seldom, seldom_images) = trained.values()
    assert same_state(often, seldom)
    assert often_images and often_images == seldom_images


@pytest.mark.parametrize(
    ("variant", "nothing_held_out", "warning"),
    [
        ("vjepa", "data.test_fraction=0", "Collapse is measured on training inputs"),
        ("lewm", "data.test_fraction=0", "collapse is measured on training frames"),
        ("vjepa2_ac", "data.held_out_episodes=0", "collapse is measured on training frames"),
    ],
)
def test_a_run_that_holds_nothing_out_measures_collapse_on_training_data_and_says_so(
    variant: str, nothing_held_out: str, warning: str, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    module, config_path, values, _ = MEDIA_RUNS[variant]
    config = shipped_config(
        config_path,
        [
            *as_overrides({**values, "runtime": {"device": "cpu"}, "run": {"dir": str(tmp_path)}}),
            nothing_held_out,
            "optimization.max_steps=1",
        ],
    )

    module.train(config)

    assert warning in caplog.text
    _, collapse = run_records(config)
    assert len(collapse) == 1
    assert_collapse_metrics(collapse, config["model"]["embedding_dimension"])


COLLAPSE_RUNS: dict[str, tuple[Any, str, dict[str, Any]]] = {
    **{variant: (module, path, values) for variant, (module, path, values, _) in MEDIA_RUNS.items()},
    "vjepa": (
        vjepa_train,
        VJEPA_CONFIG,
        {"data": FAKE_DATA, "model": {**TINY_VIDEO_MODEL, "num_frames": 4, "embedding_dimension": 192}},
    ),
    "vjepa2": (
        vjepa2_train,
        VJEPA2_CONFIG,
        {
            "data": {"num_workers": 0, "fake_data": True},
            "model": {**TINY_VIDEO_MODEL, "embedding_dimension": 192},
            "phases": {
                "pretrain": {"num_frames": 4, "batch_size": 4, "max_steps": 1},
                "cooldown": {"num_frames": 8, "batch_size": 4, "max_steps": 1},
            },
        },
    ),
}


def record_collapse_inputs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[torch.Tensor, int]]:
    """Records the inputs of each collapse measurement and the width of the widest features it makes of them."""

    measured: list[tuple[torch.Tensor, int]] = []
    collapse_metrics = diagnostics.collapse_metrics

    def recording(model: Any, inputs: Sequence[torch.Tensor], *args: Any) -> dict[str, float]:
        made = model.representations(*(x[:2] for x in inputs)).values()
        measured.append((inputs[0], max(tokens.size(-1) for tokens in made)))
        return collapse_metrics(model, inputs, *args)

    monkeypatch.setattr(diagnostics, "collapse_metrics", recording)
    return measured


def collapse_run(variant: str, tmp_path: pathlib.Path, max_steps: int, *overrides: str) -> dict[str, Any]:
    """Trains variant for max_steps, in each phase if it has them, and returns its config."""

    module, config_path, values = COLLAPSE_RUNS[variant]
    sections = [f"phases.{phase}" for phase in PHASES] if variant == "vjepa2" else ["optimization"]
    common = as_overrides({**values, "runtime": {"device": "cpu"}, "run": {"dir": str(tmp_path / "runs")}})
    limits = [f"{section}.{key}={max_steps}" for section in sections for key in ("epochs", "max_steps")]
    config = shipped_config(config_path, [*common, *limits, *overrides])
    module.train(config)
    return config


@pytest.mark.parametrize(
    ("variant", "override"),
    [
        *((variant, "") for variant in ("ijepa", "lejepa", "lewm", "vjepa2_ac")),
        ("ijepa", "model.projector=mlp model.projector_dimension=50"),
        ("ijepa", "model.projector=mlp model.projector_dimension=4"),
    ],
)
def test_collapse_is_measured_on_at_least_twice_as_many_inputs_as_the_features_are_wide(
    variant: str, override: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    measured = record_collapse_inputs(monkeypatch)

    collapse_run(variant, tmp_path, 1, *override.split())

    [(inputs, width)] = measured
    assert len(inputs) >= 2 * width


@pytest.mark.parametrize(
    ("variant", "override", "used", "wanted"),
    [
        ("vjepa", "data.test_fraction=0.1", 3, 384),
        ("vjepa2", "data.test_fraction=0.1", 3, 384),
        ("lejepa", "model.linear_head_dimension=300", 512, 600),
        ("lewm", "data.test_fraction=0 model.projector_dimension=128", 240, 256),
        ("vjepa2_ac", "data.held_out_episodes=1", 32, 48),
    ],
)
def test_collapse_is_measured_once_on_each_held_out_input_when_there_are_too_few_and_the_run_says_so(
    variant: str,
    override: str,
    used: int,
    wanted: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    measured = record_collapse_inputs(monkeypatch)

    collapse_run(variant, tmp_path, 2, *override.split(), "logging.diagnostics_every=1")

    assert measured
    for inputs, width in measured:
        assert (len(inputs), 2 * width) == (used, wanted)
        assert len(inputs.unique(dim=0)) == used
    warnings = [message for message in caplog.messages if "rankme" in message and "wanted" in message]
    assert len(warnings) == (2 if variant == "vjepa2" else 1)
    assert all(f"{used} inputs" in warning and f"{wanted} wanted" in warning for warning in warnings)


@pytest.mark.parametrize(
    ("variant", "override"), [("lewm", "model.projector_dimension=20"), ("vjepa2_ac", "data.held_out_episodes=2")]
)
def test_a_run_with_just_enough_held_out_inputs_does_not_warn(
    variant: str, override: str, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    collapse_run(variant, tmp_path, 1, override)

    assert not [message for message in caplog.messages if "wanted" in message]


@pytest.mark.parametrize(("every", "steps"), [(2, [0, 2, 3]), (3, [0, 3]), (50, [0, 3])])
@pytest.mark.parametrize("variant", COLLAPSE_RUNS)
def test_collapse_is_measured_at_the_last_step_too_and_once(
    variant: str, every: int, steps: list[int], tmp_path: pathlib.Path
) -> None:
    config = collapse_run(variant, tmp_path, 4, f"logging.diagnostics_every={every}")

    records = read_jsonl(run.run_dir(config) / "metrics.jsonl")
    phases = PHASES if variant == "vjepa2" else (None,)
    assert [(record.get("phase"), record["step"]) for record in records if "rankme" in record] == [
        (phase, step) for phase in phases for step in steps
    ]


@pytest.mark.parametrize("variant", COLLAPSE_RUNS)
def test_diagnostics_every_null_measures_no_collapse_and_trains_the_same(
    variant: str, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    measured = collapse_run(variant, tmp_path / "measured", 2)
    caplog.clear()
    off = collapse_run(variant, tmp_path / "off", 2, "logging.diagnostics_every=null")

    assert "ollapse is measured" not in caplog.text
    records, off_records = (read_jsonl(run.run_dir(config) / "metrics.jsonl") for config in (measured, off))
    assert off_records == [record for record in records if "rankme" not in record] != records
    for file in run.run_dir(off).glob("ckpt*.pt"):
        state, expected = (torch.load(run.run_dir(config) / file.name) for config in (off, measured))
        weights = "predictor" if variant == "vjepa2_ac" else "model"
        assert same_state(state[weights], expected[weights])


MASKED_PULLS = {"prediction_loss_encoder", "prediction_loss_predictor", "regularizer_loss_encoder"}
# the gradient norms logging.diagnostics=full adds for COLLAPSE_RUNS trained with a regulariser.
FULL_NORMS = {
    "ijepa": {*MASKED_PULLS, "encoder_block_0", "predictor_block_0"},
    "vjepa": {*MASKED_PULLS, "encoder_block_0", "predictor_block_0"},
    "vjepa2": {*MASKED_PULLS, "encoder_block_0", "predictor_block_0"},
    "lejepa": {
        *(f"{term}_loss_{part}" for term in LOSS_TERMS for part in ("encoder", "linear_head", "projector")),
        *("encoder_block_0", "encoder_block_1"),
    },
    "lewm": {
        *(f"{term}_loss_{part}" for term in LOSS_TERMS for part in ("encoder", "projector")),
        *("prediction_loss_predictor", "encoder_block_0", "predictor_block_0"),
    },
    "vjepa2_ac": {"teacher_loss_predictor", "rollout_loss_predictor", "predictor_block_0"},
}
FULL_ROLLOUTS = {"rollout_mse_h2", "rollout_mse_h4", *(f"rollout_copy_mse_h{h}" for h in range(1, 6))}


@pytest.mark.parametrize("variant", COLLAPSE_RUNS)
def test_full_diagnostics_add_to_what_basic_logs_and_change_neither_its_values_nor_the_training(
    variant: str, tmp_path: pathlib.Path
) -> None:
    overrides = ["logging.diagnostics_every=2", *(["loss.regularizer=sigreg"] if variant != "vjepa2_ac" else [])]
    basic, full = (
        collapse_run(variant, tmp_path / level, 3, *overrides, f"logging.diagnostics={level}")
        for level in ("basic", "full")
    )

    added = {f"{norm}_grad_norm" for norm in FULL_NORMS[variant]}
    added |= FULL_ROLLOUTS if ACTION_SIGNALS <= SIGNALS[variant] else set()
    fewer, more = (read_jsonl(run.run_dir(config) / "metrics.jsonl") for config in (basic, full))
    assert [{name: record[name] for name in old} for old, record in zip(fewer, more, strict=True)] == fewer
    for old, record in zip(fewer, more, strict=True):
        assert record.keys() - old.keys() == (added if "rankme" in old else set())
        assert all(math.isfinite(value) for name, value in record.items() if name != "phase")
        assert "rankme" not in old or old.keys() - {"phase", "step", "epoch"} == SIGNALS[variant]
    for file in run.run_dir(basic).glob("ckpt*.pt"):
        states = [torch.load(run.run_dir(config) / file.name) for config in (basic, full)]
        for key in ("model", "predictor", "encoder"):
            assert key not in states[0] or same_state(states[0][key], states[1][key])

    assert not (run.run_dir(basic) / "media").exists()
    images = read_jsonl(run.run_dir(full) / "media.jsonl")
    prefixes = {name.removesuffix("token_rankme") for name in SIGNALS[variant] if name.endswith("token_rankme")}
    phases = [f"{phase}/" for phase in PHASES] if variant == "vjepa2" else [""]
    assert {(image["kind"], image["step"]) for image in images} == {
        (f"{phase}held_out_{prefix}spectrum", step) for phase in phases for prefix in prefixes for step in (0, 2)
    }


@pytest.mark.parametrize("variant", COLLAPSE_RUNS)
def test_an_unknown_level_of_diagnostics_is_refused_before_the_run_directory_is_made(
    variant: str, tmp_path: pathlib.Path
) -> None:
    with pytest.raises(ValueError, match=r"^logging\.diagnostics is 'all'\. Set it to basic or full\.$"):
        collapse_run(variant, tmp_path, 1, "logging.diagnostics=all")

    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("variant", COLLAPSE_RUNS)
@pytest.mark.parametrize("every", [0, -2])
def test_a_diagnostics_interval_below_one_is_refused_before_the_run_directory_is_made(
    every: int, variant: str, tmp_path: pathlib.Path
) -> None:
    with pytest.raises(ValueError, match=rf"^logging\.diagnostics_every is {every}\. Set it "):
        collapse_run(variant, tmp_path, 1, f"logging.diagnostics_every={every}")

    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("variant", MEDIA_RUNS)
def test_a_run_that_raises_leaves_no_hook_on_its_model(
    variant: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, config_path, values, _ = MEDIA_RUNS[variant]
    values = {
        **values,
        "runtime": {"device": "cpu"},
        "run": {"dir": str(tmp_path / "runs")},
        "logging": {"media_every": 1},
    }
    config = shipped_config(config_path, as_overrides(values))
    if "data_dir" in config["data"]:
        config["data"]["data_dir"] = str(tmp_path / "no-data")
    models = []

    def crash(model: nn.Module, *args: Any, **kwargs: Any) -> None:
        models.append(model)
        raise Crash

    monkeypatch.setattr(training, "optimize", crash)
    with pytest.raises(Crash):
        module.train(config)

    assert not any(part._forward_hooks for part in models[0].modules())


def test_vjepa_trains_max_steps_on_fake_kinetics_and_saves_a_checkpoint_that_loads(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    no_data = tmp_path / "no-data"
    config = shipped_config(
        VJEPA_CONFIG,
        as_overrides(
            {
                "runtime": {"device": "cpu"},
                "data": {"data_dir": str(no_data), "batch_size": 4, "num_workers": 0, "fake_data": True},
                "model": {"num_frames": 4, **TINY_VIDEO_MODEL},
                "optimization": {"epochs": 2, "max_steps": STEPS},
                "run": {"dir": str(tmp_path / "runs")},
                "logging": {"log_every": 1, "diagnostics_every": 1},
            }
        ),
    )
    built = record_builds(monkeypatch, vjepa_train, "build_model")

    caplog.set_level(logging.INFO)

    model = vjepa_train.train(config)

    assert isinstance(model, JEPA)
    assert_finite(model)
    checkpoint = load_checkpoint(run.run_dir(config) / "ckpt.pt", {"model", "optimizer", "epoch", "step", "config"})
    assert checkpoint["epoch"] == 1
    assert checkpoint["config"] == config
    assert same_state(checkpoint["model"], model.state_dict())
    vjepa_train.build_model(config).load_state_dict(checkpoint["model"], strict=True)
    assert_trained_with_ema(model, start=built[0][1], end=checkpoint["model"])
    assert torch.equal(built[0][1]["predictor.mask_token"], torch.zeros_like(built[0][1]["predictor.mask_token"]))
    assert len(checkpoint["model"]["predictor.mask_token"]) == len(config["views"]["num_target_blocks"]) == 2
    output = "\n".join(caplog.messages)
    pattern = r"^epoch \d+ step (\d+) loss (\S+) lr (\S+) wd (\S+) prediction_loss (\S+)$"
    assert len(logged_steps(output, pattern)) == STEPS
    assert len(logged_steps(output, "^" + COLLAPSE)) == STEPS
    records, collapse = run_records(config)
    assert [record["step"] for record in collapse] == list(range(STEPS))
    assert [record["step"] for record in records] == list(range(STEPS))
    schedule_steps = round(STEPS * config["optimization"]["schedule_scale"])
    assert [record["wd"] for record in records] == pytest.approx(cosine_weight_decay(config, schedule_steps))
    assert_collapse_metrics(collapse, config["model"]["embedding_dimension"])
    assert not no_data.exists()


class VJEPA2Run(NamedTuple):
    config: dict[str, Any]
    models: list[tuple[JEPA, State]]
    output: str


@pytest.fixture(scope="module")
def vjepa2_run(tmp_path_factory: pytest.TempPathFactory) -> VJEPA2Run:
    """Both V-JEPA 2 phases, run through main() so its hand-over of weights is the one under test."""

    tmp_path = tmp_path_factory.mktemp("vjepa2")
    phase = {"batch_size": 4, "epochs": 2, "max_steps": STEPS}
    overrides = as_overrides(
        {
            "runtime": {"device": "cpu"},
            "data": {"data_dir": str(tmp_path / "no-data"), "num_workers": 0, "fake_data": True},
            "model": TINY_VIDEO_MODEL,
            "phases": {"pretrain": {"num_frames": 4, **phase}, "cooldown": {"num_frames": 8, **phase}},
            "run": {"dir": str(tmp_path / "runs")},
            "logging": {"log_every": 1, "diagnostics_every": 1, "media_every": 4},
        }
    )
    with pytest.MonkeyPatch.context() as monkeypatch, logged() as output:
        built = record_builds(monkeypatch, vjepa_train, "build_model")
        run_main(monkeypatch, training.main, VJEPA2_CONFIG, overrides)
    return VJEPA2Run(shipped_config(VJEPA2_CONFIG, overrides), built, output.getvalue())


def test_vjepa2_keeps_the_media_of_each_phase_apart_because_their_steps_start_again(vjepa2_run: VJEPA2Run) -> None:
    path = run.run_dir(vjepa2_run.config)
    media = read_jsonl(path / "media.jsonl")

    assert [(record["step"], record["kind"]) for record in media] == [
        (step, f"{phase}/{kind}") for phase in PHASES for step in (0, 4) for kind in MASKED_MEDIA
    ]
    assert len({record["path"] for record in media}) == len(media)
    assert all((path / record["path"]).is_file() for record in media)


def test_vjepa2_trains_both_phases_and_the_cooldown_starts_from_the_pretrained_weights(vjepa2_run: VJEPA2Run) -> None:
    config = vjepa2_run.config
    assert [type(model) for model, _ in vjepa2_run.models] == [JEPA, JEPA]

    checkpoints = {}
    for phase, (model, _) in zip(PHASES, vjepa2_run.models, strict=True):
        assert_finite(model)
        name = "ckpt-pretrain.pt" if phase == "pretrain" else "ckpt.pt"
        checkpoint = load_checkpoint(
            run.run_dir(config) / name, {"model", "optimizer", "epoch", "step", "phase", "config"}
        )
        assert checkpoint["phase"] == phase
        assert checkpoint["config"] == config
        assert same_state(checkpoint["model"], model.state_dict())
        num_frames = config["phases"][phase]["num_frames"]
        phase_config = {**config, "model": {**config["model"], "num_frames": num_frames}}
        vjepa_train.build_model(phase_config).load_state_dict(checkpoint["model"], strict=True)
        pattern = rf"^\[{phase}\] epoch \d+ step (\d+) loss (\S+) lr (\S+) prediction_loss (\S+)$"
        assert len(logged_steps(vjepa2_run.output, pattern)) == STEPS
        assert len(logged_steps(vjepa2_run.output, rf"^\[{phase}\] " + COLLAPSE)) == STEPS
        checkpoints[phase] = checkpoint["model"]

    records, collapse = run_records(config, RUN_FILES | {"ckpt-pretrain.pt", "media", "media.jsonl"})
    for logged_records in (records, collapse):
        assert [(record["phase"], record["step"]) for record in logged_records] == [
            (phase, step) for phase in PHASES for step in range(STEPS)
        ]
    assert_collapse_metrics(collapse, config["model"]["embedding_dimension"])

    (pretrain_model, pretrain_birth), (cooldown_model, cooldown_birth) = vjepa2_run.models
    pretrained, cooled = checkpoints["pretrain"], checkpoints["cooldown"]
    assert_trained_with_ema(pretrain_model, start=pretrain_birth, end=pretrained)
    assert_trained_with_ema(cooldown_model, start=pretrained, end=cooled)

    # The cooldown model is born random, then loads the pretrained weights. At EMA 0.998 its target encoder
    # moves about 1% of the way to the context encoder in 5 steps, so it must end up next to the pretrained one.
    target = "target_encoder."
    from_pretrained = distance(sub_state(cooled, target), sub_state(pretrained, target))
    from_random = distance(sub_state(cooldown_birth, target), sub_state(pretrained, target))
    assert from_pretrained < 0.05 * from_random, "the cooldown did not start from the pretrained weights"
    assert not pathlib.Path(config["data"]["data_dir"]).exists()


class ACRun(NamedTuple):
    overrides: list[str]
    config: dict[str, Any]
    encoder: nn.Module
    predictor: nn.Module
    encoder_at_load: State
    predictor_at_birth: State
    output: str


def ac_overrides(tmp_path: pathlib.Path, encoder_checkpoint: str | None) -> list[str]:
    return as_overrides(
        {
            "encoder_checkpoint": encoder_checkpoint,
            "runtime": {"device": "cpu"},
            "data": {"num_episodes": AC_EPISODES, "batch_size": AC_BATCH},
            "views": {"num_frames": 4},
            "model": TINY_VIDEO_MODEL,
            "optimization": {"epochs": AC_EPOCHS},
            "run": {"dir": str(tmp_path / "runs")},
            "logging": {"log_every": 1, "diagnostics_every": 1},
        }
    )


def train_ac_recorded(overrides: list[str]) -> ACRun:
    config = shipped_config(AC_CONFIG, overrides)
    with pytest.MonkeyPatch.context() as monkeypatch, logged() as output:
        encoders = record_builds(monkeypatch, train_ac, "load_frozen_encoder")
        predictors = record_builds(monkeypatch, components, "build_predictor")
        predictor = train_ac.train(config)
    [(encoder, encoder_at_load)] = encoders
    return ACRun(overrides, config, encoder, predictor, encoder_at_load, predictors[0][1], output.getvalue())


def assert_ac_run_trained_only_the_predictor(ac: ACRun) -> None:
    model_config = ac.config["model"]
    assert isinstance(ac.predictor, BlockCausalPredictor)
    assert_finite(ac.predictor)
    checkpoint = load_checkpoint(
        run.run_dir(ac.config) / "ckpt.pt", {"predictor", "encoder", "optimizer", "epoch", "step", "config"}
    )
    assert checkpoint["epoch"] == AC_EPOCHS - 1
    assert checkpoint["config"] == ac.config
    assert same_state(checkpoint["predictor"], ac.predictor.state_dict())

    fresh = BlockCausalPredictor(
        model_config["image_size"] // model_config["patch_size"],
        model_config["embedding_dimension"],
        model_config["predictor_dimension"],
        model_config["predictor_depth"],
        model_config["predictor_num_heads"],
        action_dimension=2,
        state_dimension=2,
    )
    fresh.load_state_dict(checkpoint["predictor"], strict=True)
    train_ac.load_frozen_encoder(None, model_config).load_state_dict(checkpoint["encoder"], strict=True)

    for name, _ in ac.predictor.named_parameters():
        assert not torch.equal(checkpoint["predictor"][name], ac.predictor_at_birth[name]), f"{name} did not train"
    assert same_state(checkpoint["encoder"], ac.encoder_at_load), "the frozen encoder changed during training"
    assert not any(module.training for module in ac.encoder.modules())
    assert all(param.grad is None and not param.requires_grad for param in ac.encoder.parameters())

    pattern = r"^epoch \d+ step (\d+) loss (\S+) lr (\S+) teacher_loss (\S+) rollout_loss (\S+)$"
    assert len(logged_steps(ac.output, pattern)) == AC_EPOCHS * AC_EPISODES // AC_BATCH
    records, collapse = run_records(ac.config)
    assert len(records) == len(collapse) == AC_EPOCHS * AC_EPISODES // AC_BATCH
    assert_collapse_metrics(collapse, ac.config["model"]["embedding_dimension"])
    assert len({record["token_rankme"] for record in collapse}) == 1, "the encoder is frozen"


@pytest.fixture(scope="module")
def ac_run(tmp_path_factory: pytest.TempPathFactory) -> ACRun:
    """V-JEPA 2-AC trained on a random frozen encoder."""

    return train_ac_recorded(ac_overrides(tmp_path_factory.mktemp("vjepa2_ac"), encoder_checkpoint=None))


def test_vjepa2_ac_with_a_random_encoder_trains_the_predictor_and_leaves_the_encoder_untouched(ac_run: ACRun) -> None:
    assert_ac_run_trained_only_the_predictor(ac_run)


def test_vjepa2_ac_loads_the_target_encoder_from_a_vjepa2_checkpoint(
    tmp_path: pathlib.Path, vjepa2_run: VJEPA2Run
) -> None:
    encoder_checkpoint = str(run.run_dir(vjepa2_run.config) / "ckpt.pt")

    ac = train_ac_recorded(ac_overrides(tmp_path, encoder_checkpoint))

    assert_ac_run_trained_only_the_predictor(ac)
    vjepa2_weights = torch.load(encoder_checkpoint, map_location="cpu")["model"]
    assert same_state(ac.encoder_at_load, sub_state(vjepa2_weights, "target_encoder."))


def test_vjepa2_ac_takes_its_encoder_settings_from_the_checkpoint_and_keeps_them_for_a_resume_and_the_eval(
    tmp_path: pathlib.Path, vjepa2_run: VJEPA2Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder_checkpoint = str(run.run_dir(vjepa2_run.config) / "ckpt.pt")
    overrides = [*ac_overrides(tmp_path, encoder_checkpoint), "model.depth=3", "model.predictor_depth=2"]

    run_main(monkeypatch, training.main, AC_CONFIG, overrides)
    run_main(monkeypatch, training.main, AC_CONFIG, [*overrides, "run.resume=true"])

    config, checkpoint = run.load_trained(run.run_dir(shipped_config(AC_CONFIG, overrides)))
    assert (config["model"]["depth"], config["model"]["predictor_depth"]) == (TINY_VIDEO_MODEL["depth"], 2)
    model = train_ac.load_world_model(config, checkpoint, torch.device("cpu"))
    assert same_state(model.encoder.state_dict(), checkpoint["encoder"])


def test_vjepa2_ac_holds_the_peak_rate_between_a_warmup_and_a_decay_that_must_fit_the_run(ac_run: ACRun) -> None:
    # the run is too short for its 5% warmup and decay to last a step, so every step holds the peak.
    rates = [record["lr"] for record in run_records(ac_run.config)[0]]
    assert len(rates) > 1 and rates == [ac_run.config["optimization"]["lr"]] * len(rates)

    optimization = {**ac_run.config["optimization"], "warmup_fraction": 0.6, "decay_fraction": 0.5}
    with pytest.raises(ValueError, match="shares of one run"):
        train_ac.check({**ac_run.config, "optimization": optimization})


def test_vjepa2_ac_stops_at_max_steps(tmp_path: pathlib.Path) -> None:
    ac = train_ac_recorded([*ac_overrides(tmp_path, None), *as_overrides({"optimization": {"max_steps": 2}})])

    assert re.findall(r"^epoch \d+ step (\d+) loss ", ac.output, re.MULTILINE) == ["0", "1"]
    assert [record["step"] for record in run_records(ac.config)[0]] == [0, 1]


@pytest.mark.parametrize("rollout_steps", [0, 4])
def test_vjepa2_ac_refuses_a_rollout_the_windows_cannot_hold_before_starting_a_run(
    rollout_steps: int, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    overrides = [*ac_overrides(tmp_path, None), f"loss.rollout_steps={rollout_steps}"]
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, training.main, AC_CONFIG, overrides)

    assert exit_info.value.code == 2
    assert f"loss.rollout_steps is {rollout_steps}, but a window of 4 frames" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def train_tiny_ijepa(tmp_path: pathlib.Path, name: str, seed: int) -> State:
    """Trains a tiny I-JEPA for 2 steps as run name and returns its final weights."""

    config = shipped_config(
        IJEPA_CONFIG,
        as_overrides(
            {
                "runtime": {"device": "cpu"},
                "run": {"dir": str(tmp_path), "name": name, "seed": seed},
                "data": {"data_dir": str(tmp_path / "no-data"), "batch_size": 4, "num_workers": 0, "fake_data": True},
                "model": TINY_IMAGE_MODEL,
                "optimization": {"max_steps": 2},
            }
        ),
    )
    return clone_state(ijepa_train.train(config))


def test_a_train_called_from_python_logs_its_progress_without_a_logging_setup(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = shipped_config(
        IJEPA_CONFIG,
        as_overrides(
            {
                "runtime": {"device": "cpu"},
                "data": {"batch_size": 4, "num_workers": 0, "fake_data": True},
                "model": TINY_IMAGE_MODEL,
                "optimization": {"max_steps": 1},
                "run": {"dir": str(tmp_path / "runs")},
            }
        ),
    )
    package = logging.getLogger("jepa_playground")
    original = package.level
    package.setLevel(logging.NOTSET)
    try:
        ijepa_train.train(config)
    finally:
        package.setLevel(original)

    assert any(message.startswith("epoch 0 step 0 loss") for message in caplog.messages)


def test_ijepa_runs_with_the_same_seed_end_with_the_same_weights(tmp_path: pathlib.Path) -> None:
    first = train_tiny_ijepa(tmp_path, "first", seed=0)

    assert same_state(train_tiny_ijepa(tmp_path, "same_seed", seed=0), first)
    assert not same_state(train_tiny_ijepa(tmp_path, "other_seed", seed=1), first)


@pytest.mark.parametrize(
    ("relative_path", "overrides", "message"),
    [
        (IJEPA_CONFIG, ["runtime.device=cuda"], "runtime.device is 'cuda', which is not available here"),
        (IJEPA_CONFIG, ["variant=my.methd.train"], "there is no module named 'my'"),
        (IJEPA_CONFIG, ["model.num_heads=5"], "model.num_heads is 5, which does not divide"),
        (
            AC_CONFIG,
            ["encoder_checkpoint=null", "model.predictor_num_heads=5"],
            "model.predictor_num_heads is 5, which does not divide model.predictor_dimension, 192.",
        ),
        (IJEPA_CONFIG, ["model.image_size=33"], "model.image_size is 33, not a multiple of model.patch_size, 4."),
        (VJEPA_CONFIG, ["model.num_frames=1"], "model.num_frames is 1, but a clip needs at least 2 frames."),
        (
            VJEPA2_CONFIG,
            ["phases.pretrain.num_frames=1", "model.tubelet_size=1"],
            "phases.pretrain.num_frames is 1, but a clip needs at least 2 frames.",
        ),
        (VJEPA_CONFIG, ["model.num_frames=15"], "model.num_frames is 15, not a multiple of model.tubelet_size, 2."),
        (
            VJEPA2_CONFIG,
            ["phases.pretrain.num_frames=15"],
            "phases.pretrain.num_frames is 15, not a multiple of model.tubelet_size, 2.",
        ),
        (
            VJEPA2_CONFIG,
            ["phases.cooldown.num_frames=31"],
            "phases.cooldown.num_frames is 31, not a multiple of model.tubelet_size, 2.",
        ),
        (IJEPA_CONFIG, ["runtime.amp=fp8"], "runtime.amp is 'fp8'. Set it to none or bf16."),
        (IJEPA_CONFIG, ["logging.diagnostics_every=0"], "logging.diagnostics_every is 0. Set it to 1 or more, or to"),
        (IJEPA_CONFIG, ["logging.diagnostics=all"], "logging.diagnostics is 'all'. Set it to basic or full."),
        (
            IJEPA_CONFIG,
            ["model.projector_hidden=[64]"],
            "projector_hidden is only used when model.projector is mlp",
        ),
        (
            IJEPA_CONFIG,
            ["model.projector_activation=relu"],
            "model.projector_activation is only used when model.projector",
        ),
        (
            IJEPA_CONFIG,
            ["model.projector_dimension=64"],
            "model.projector_dimension is only used when model.projector is",
        ),
        *(
            (config, ["model.projector=mlp", "model.projector_dimension=0"], "model.projector_dimension is 0. Set it")
            for config in (IJEPA_CONFIG, VJEPA_CONFIG, VJEPA2_CONFIG, LEJEPA_CONFIG, LEWM_CONFIG)
        ),
        (IJEPA_CONFIG, ["model.projector=linear"], "model.projector is 'linear'; use one of: none, mlp."),
        (
            IJEPA_CONFIG,
            ["model.projector=mlp", "model.projector_activation=tanh"],
            "model.projector_activation is 'tanh'; use one of: relu, gelu.",
        ),
        (
            IJEPA_CONFIG,
            ["model.projector=mlp", "model.projector_hidden=[]", "model.projector_activation=relu"],
            "model.projector_activation is only used between layers, and model.projector_hidden is []",
        ),
        (IJEPA_CONFIG, ["loss.regularizer_input=context"], "loss.regularizer_input is only used when loss.regularizer"),
        (
            IJEPA_CONFIG,
            ["loss.regularizer=vicreg", "loss.sigreg_num_slices=8"],
            "loss.sigreg_num_slices is only used when loss.regularizer is sigreg",
        ),
        (
            IJEPA_CONFIG,
            ["loss.regularizer=sigreg", "loss.regularizer_input=context_and_target"],
            "loss.regularizer_input is 'context_and_target', which needs loss.target=backprop",
        ),
        (
            IJEPA_CONFIG,
            ["loss.regularizer=vicreg", "loss.regularizer_input=context_and_target", "loss.target=stopgrad"],
            "with 'stopgrad' no gradient reaches the target's embeddings",
        ),
        *(
            (config, ["loss.regularizer=sigreg", "loss.regularizer_input=context_and_target"], "needs loss.target=")
            for config in (VJEPA_CONFIG, VJEPA2_CONFIG)
        ),
        *(
            (config, [f"{key}={value}"], f"{key} is only used when")
            for config in (VJEPA_CONFIG, VJEPA2_CONFIG)
            for key, value in (
                ("model.projector_hidden", "[64]"),
                ("model.projector_activation", "relu"),
                ("model.projector_dimension", "64"),
                ("loss.regularizer_input", "context"),
                ("loss.sigreg_num_slices", "8"),
            )
        ),
        *(
            (
                config,
                ["views.type=tube"],
                "views.type is 'tube', which is not known. Set it to one of: multiblock, multiblock_3d, augmented, win",
            )
            for config in (IJEPA_CONFIG, VJEPA_CONFIG, VJEPA2_CONFIG, LEJEPA_CONFIG, LEWM_CONFIG)
        ),
        (
            IJEPA_CONFIG,
            ["views.type=multiblock_3d"],
            "views.type is 'multiblock_3d', which does not take views.target_scale, views.context_scale. It takes: "
            "num_target_blocks, spatial_scales, target_aspect_ratio, min_keep.",
        ),
        *(
            (config, ["views.type=multiblock"], "'multiblock', which does not take views.spatial_scales.")
            for config in (VJEPA_CONFIG, VJEPA2_CONFIG)
        ),
        *(
            (config, ["views.num_target_blocks=[8,2,4]"], "views.spatial_scales is [0.15, 0.7], but each is a list")
            for config in (VJEPA_CONFIG, VJEPA2_CONFIG)
        ),
        (IJEPA_CONFIG, ["loss.regularizer_input=target"], "is 'target'; use one of: context, context_and_target."),
        (IJEPA_CONFIG, ["loss.target_normalization=l2"], "loss.target_normalization is 'l2'; use one of: layer_norm"),
        *(
            (config, [f"model.predictor={name}"], f"model.predictor is '{name}', which {reason}")
            for config in (IJEPA_CONFIG, VJEPA_CONFIG, VJEPA2_CONFIG)
            for name, reason in (
                ("none", "reads no positions, but this method predicts masked positions."),
                ("causal_adaln", "requires conditioning, but this method has positions."),
                ("block_causal", "requires conditioning, but this method has positions."),
            )
        ),
        *(
            (config, [f"model.predictor={name}", *others], f"'{name}', which requires positions, but this method has")
            for config, others in ((LEWM_CONFIG, ["data.fake_data=true"]), (AC_CONFIG, ["encoder_checkpoint=null"]))
            for name in ("transformer", "transformer_rope")
        ),
        (
            LEWM_CONFIG,
            ["model.predictor=block_causal", "data.fake_data=true"],
            "model.predictor is 'block_causal', which needs model.predictor_dimension, not in this method's config.",
        ),
        (
            AC_CONFIG,
            ["model.predictor=causal_adaln", "encoder_checkpoint=null"],
            "which needs model.predictor_head_dimension, model.predictor_mlp_dimension, model.predictor_dropout, "
            "model.predictor_output_hidden, not in this method's config.",
        ),
        *(
            (AC_CONFIG, ["encoder_checkpoint=null", override], message)
            for override, message in (
                ("model.predictor=none", "'none', but the predictor is all that V-JEPA 2-AC trains."),
                ("model.predictor=transformer", "'transformer', which requires positions, but this method has condit"),
                ("model.predictor_dropout=0.1", "Unknown config key model.predictor_dropout."),
                ("views.type=augmented", "'augmented', which does not take views.num_frames."),
                ("views.num_frames=1", "'windows', whose num_frames is 1, but a window needs at least 2"),
                ("views.num_frames=2", "loss.rollout_steps is 2, but a window of 2 frames has 1 to predict; use 1 to"),
                ("model.image_size=32", "made inputs of shape [8, 3, 64, 64], but the model takes [8, 3, 32, 32]."),
                ("data.num_episodes=0", "nothing to train on: the dataset has 0 samples and views.type, 'windows',"),
                ("data.num_frames=8", "Unknown config key data.num_frames."),
                ("loss.auto_steps=2", "Unknown config key loss.auto_steps."),
                ("loss.target=stopgrad", "Unknown config key loss.target."),
                ("loss.regularizer=sigreg", "Unknown config key loss.regularizer."),
                ("model.projector=mlp", "Unknown config key model.projector."),
            )
        ),
        (LEWM_CONFIG, ["model.predictor=gru"], "is 'gru'; use one of: none, transformer, transformer_rope, causal_"),
        *(
            (LEWM_CONFIG, ["model.predictor=none", override], f"{key} is not used when model.predictor is 'none'.")
            for key, override in (
                (override.partition("=")[0], override)
                for override in (
                    "model.predictor_depth=2",
                    "model.predictor_num_heads=2",
                    "model.predictor_head_dimension=8",
                    "model.predictor_mlp_dimension=32",
                    "model.predictor_dropout=0.2",
                    "model.predictor_output_hidden=32",
                )
            )
        ),
        (LEJEPA_CONFIG, ["loss.target=ema"], "'ema', but this method keeps no EMA copy of its encoder. Use stopgrad"),
        (LEJEPA_CONFIG, ["model.pool=max"], "model.pool is 'max'; use one of: class_token, mean."),
        (LEJEPA_CONFIG, ["views.num_views=0"], "views.num_views is 0, but an image needs at least one view."),
        (LEJEPA_CONFIG, ["loss.regularizer_input=context"], "Unknown config key loss.regularizer_input."),
        (LEJEPA_CONFIG, ["model.predictor_depth=2"], "Unknown config key model.predictor_depth."),
        (LEJEPA_CONFIG, ["model.projector_hidden=64"], "model.projector_hidden is [2048, 2048] (list) in the config"),
        (LEJEPA_CONFIG, ["loss.regularizer=vicreg", "loss.sigreg_num_slices=8"], "loss.sigreg_num_slices is only used"),
        (LEJEPA_CONFIG, ["loss.regularizer=none", "loss.regularizer_weight=0.1"], "loss.regularizer_weight is only"),
        *(
            (LEJEPA_CONFIG, ["model.projector=none", f"{key}={value}"], f"{key} is only used when model.projector is")
            for key, value in (
                ("model.projector_hidden", "[64]"),
                ("model.projector_activation", "gelu"),
                ("model.projector_dimension", "64"),
            )
        ),
        (
            LEJEPA_CONFIG,
            ["model.projector_hidden=[]", "model.projector_activation=gelu"],
            "model.projector_activation is only used between layers, and model.projector_hidden is []",
        ),
        *(
            (LEJEPA_CONFIG, [f"{key}=mystery"], f"{key} is 'mystery'; use one of: ")
            for key in ("model.projector", "loss.prediction", "loss.target", "loss.target_normalization")
        ),
        *(
            (LEJEPA_CONFIG, [f"model.predictor={name}"], f"'{name}', which requires {what}, but this method has none.")
            for name, what in (
                ("transformer", "positions"),
                ("transformer_rope", "positions"),
                ("causal_adaln", "conditioning"),
                ("block_causal", "conditioning"),
            )
        ),
        (LEWM_CONFIG, ["loss.target=ema"], "'ema', but this method keeps no EMA copy of its encoder. Use stopgrad"),
        (LEWM_CONFIG, ["model.pool=max"], "model.pool is 'max'; use one of: class_token, mean."),
        (LEWM_CONFIG, ["views.num_frames=1"], "'windows', whose num_frames is 1, but a window needs at least 2"),
        (LEWM_CONFIG, ["views.type=augmented"], "'augmented', which does not take views.num_frames."),
        (LEWM_CONFIG, ["model.history_size=3"], "Unknown config key model.history_size."),
        (LEWM_CONFIG, ["loss.rollout_steps=2"], "Unknown config key loss.rollout_steps."),
        (LEWM_CONFIG, ["model.projector_hidden=64"], "model.projector_hidden is [2048] (list) in the config"),
        (LEWM_CONFIG, ["loss.regularizer=vicreg", "loss.sigreg_num_slices=8"], "loss.sigreg_num_slices is only used"),
        *(
            (LEWM_CONFIG, ["loss.regularizer=none", f"{key}={value}"], f"{key} is only used when loss.regularizer is")
            for key, value in (("loss.regularizer_weight", "0.1"), ("loss.regularizer_input", "context"))
        ),
        *(
            (LEWM_CONFIG, ["model.projector=none", f"{key}={value}"], f"{key} is only used when model.projector is")
            for key, value in (
                ("model.projector_hidden", "[64]"),
                ("model.projector_activation", "relu"),
                ("model.projector_dimension", "64"),
            )
        ),
        (
            LEWM_CONFIG,
            ["model.projector_hidden=[]", "model.projector_activation=relu"],
            "model.projector_activation is only used between layers, and model.projector_hidden is []",
        ),
        *(
            (LEWM_CONFIG, [f"{key}=mystery"], f"{key} is 'mystery'; use one of: ")
            for key in (
                "model.projector",
                "loss.prediction",
                "loss.target",
                "loss.target_normalization",
                "loss.regularizer_input",
            )
        ),
        ("ijepa/configs/missing.yaml", [], "is neither a file nor the name of a shipped config"),
    ],
)
def test_a_setting_that_cannot_work_exits_with_one_line_before_the_run_directory_is_made(
    relative_path: str,
    overrides: list[str],
    message: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, training.main, relative_path, [f"run.dir={tmp_path / 'runs'}", *overrides])

    assert exit_info.value.code == 2
    usage, error = capsys.readouterr().err.splitlines()
    assert usage.startswith("usage: main") and error.startswith("main: error: ") and message in error
    assert not (tmp_path / "runs").exists()


def test_data_smaller_than_one_batch_exits_with_one_line_and_no_checkpoint(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # fake Kinetics trains on 17 clips, and the loader drops a batch that is not full.
    overrides = [f"run.dir={tmp_path}", "runtime.device=cpu", "data.fake_data=true", "data.num_workers=0"]

    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, training.main, VJEPA_CONFIG, [*overrides, "data.batch_size=18"])

    assert exit_info.value.code == 2
    error = capsys.readouterr().err.splitlines()[-1]
    assert error.startswith("main: error: The training data has 17 samples, which is less than one batch of 18")
    assert not list(tmp_path.rglob("ckpt*.pt"))


def test_a_file_train_cannot_find_exits_with_one_line(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def train(config: dict[str, Any]) -> None:
        raise FileNotFoundError("the dataset is not there")

    monkeypatch.setattr(sys, "argv", ["main", str(VARIANTS / IJEPA_CONFIG), f"run.dir={tmp_path}"])
    monkeypatch.setitem(variants.METHODS, "ijepa", dataclasses.replace(variants.METHODS["ijepa"], train=train))

    with pytest.raises(SystemExit) as exit_info:
        training.main()

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == "main: error: the dataset is not there"


def test_a_taken_run_name_exits_with_one_line_naming_the_run_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module, relative_path = ijepa_train, IJEPA_CONFIG
    overrides = [f"run.dir={tmp_path}", "runtime.device=cpu"]
    taken = run.start_run(shipped_config(relative_path, overrides), torch.device("cpu"))
    run.log(taken, {"step": 0, "loss": 1.5})
    # If the name were wrongly accepted, fail here rather than start a real training.
    monkeypatch.setattr(module, "build", lambda *args: pytest.fail("main() trained in a taken run directory"))

    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, training.main, relative_path, overrides)

    assert exit_info.value.code == 2
    usage, error = capsys.readouterr().err.splitlines()
    assert usage.startswith("usage: main")
    assert error.startswith(f"main: error: {taken} already holds a run")
    assert "run.name=" in error and "run.resume=true" in error


@pytest.mark.parametrize(
    ("main", "relative_path", "overrides", "error"),
    [
        (training.main, LEWM_CONFIG, ["data.fake_data=false", "data.path={tmp}/missing.lance"], "data.path"),
        (training.main, AC_CONFIG, ["encoder_checkpoint={tmp}/missing.pt"], "encoder_checkpoint"),
        (training.main, VJEPA2_CONFIG, ["pretrain_checkpoint={tmp}/missing.pt"], "pretrain_checkpoint"),
        (training.main, IJEPA_CONFIG, ["run.seed=-1"], "run.seed"),
    ],
)
def test_a_setting_that_cannot_work_exits_before_the_run_directory_is_made(
    main: Callable[[], None],
    relative_path: str,
    overrides: list[str],
    error: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    common = [f"run.dir={tmp_path}/runs", "runtime.device=cpu"]

    with pytest.raises(SystemExit) as exit_info:
        run_main(
            monkeypatch, main, relative_path, [*common, *(override.format(tmp=tmp_path) for override in overrides)]
        )

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1].startswith(f"main: error: {error} is")
    assert not (tmp_path / "runs").exists()


def test_a_train_command_prints_its_progress_and_last_line_on_stdout(tmp_path: pathlib.Path) -> None:
    overrides = as_overrides(
        {
            "runtime": {"device": "cpu", "amp": "none"},
            "data": {"data_dir": str(tmp_path / "no-data"), "batch_size": 4, "num_workers": 0, "fake_data": True},
            "model": TINY_IMAGE_MODEL,
            "optimization": {"max_steps": 1},
            "run": {"dir": str(tmp_path / "runs")},
        }
    )
    command = [sys.executable, "-m", "jepa_playground.variants.ijepa.train", str(VARIANTS / IJEPA_CONFIG), *overrides]

    result = subprocess.run(command, capture_output=True, text=True, check=True)

    lines = result.stdout.splitlines()
    assert lines[0].startswith("device cpu, ") and lines[1].startswith("epoch 0 step 0 loss ")
    assert lines[-1] == f"saved {tmp_path / 'runs' / 'ijepa_cifar10' / 'ckpt.pt'}"
