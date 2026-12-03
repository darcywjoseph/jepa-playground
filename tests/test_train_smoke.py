"""Smoke tests: each train script and the planner run a few steps of the shipped config on fake data on CPU."""

import contextlib
import copy
import io
import math
import pathlib
import re
import sys
from collections.abc import Callable
from typing import Any, NamedTuple, cast

import pytest
import torch
import yaml
from torch import nn

import jepa_playground
from jepa_playground.utils import training_utils
from jepa_playground.variants.ijepa import train as ijepa_train
from jepa_playground.variants.ijepa.model import IJEPA
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa.model import VJEPA
from jepa_playground.variants.vjepa2 import plan, toy_env, train_ac
from jepa_playground.variants.vjepa2 import train as vjepa2_train
from jepa_playground.variants.vjepa2.ac_predictor import ACPredictor
from jepa_playground.variants.vjepa2.model import VJEPA2

VARIANTS = pathlib.Path(jepa_playground.__file__).parent / "variants"
STEPS = 5
PHASES = ("pretrain", "cooldown")
State = dict[str, torch.Tensor]

# Image sizes and patch sizes stay as shipped: on a 4x4 patch grid the I-JEPA block masks leave too few
# context tokens in about 15% of batches. Two heads of 12 numbers keep every RoPE axis rotating.
TINY_VIDEO_MODEL = {
    "embedding_dimension": 24,
    "depth": 1,
    "num_heads": 2,
    "predictor_dimension": 24,
    "predictor_depth": 1,
}
AC_EPISODES, AC_BATCH, AC_EPOCHS = 6, 2, 2


def override(config: dict[str, Any], overrides: dict[str, Any], where: str = "") -> dict[str, Any]:
    """Returns a copy of config with the nested overrides applied.

    Args:
        config: nested config dict, as from training_utils.load_config.
        overrides: nested dict of the values to replace.
        where: dotted path of config, for the error message.

    Returns:
        The new config. config itself is unchanged.

    Raises:
        KeyError: if an overridden key is not in config, so a renamed config key fails loudly.
    """

    merged = copy.deepcopy(config)
    for key, value in overrides.items():
        if key not in merged:
            raise KeyError(f"{where}{key} is not in the config")
        merged[key] = override(merged[key], value, f"{where}{key}.") if isinstance(value, dict) else value
    return merged


def shipped_config(relative_path: str, overrides: dict[str, Any]) -> dict[str, Any]:
    return override(training_utils.load_config(str(VARIANTS / relative_path)), overrides)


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


def run_main(monkeypatch: pytest.MonkeyPatch, main: Callable[[], None], config: dict[str, Any], path: str) -> None:
    pathlib.Path(path).write_text(yaml.safe_dump(config))
    monkeypatch.setattr(sys, "argv", ["main", path])
    main()


def load_checkpoint(path: str, keys: set[str]) -> dict[str, Any]:
    assert pathlib.Path(path).is_file()
    checkpoint = torch.load(path, map_location="cpu")
    assert set(checkpoint) == keys
    return checkpoint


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


def test_override_rejects_a_key_the_config_does_not_have() -> None:
    config = {"data": {"batch_size": 32}}

    assert override(config, {"data": {"batch_size": 4}}) == {"data": {"batch_size": 4}}
    assert config == {"data": {"batch_size": 32}}
    with pytest.raises(KeyError, match="data.batchsize"):
        override(config, {"data": {"batchsize": 4}})


def test_ijepa_trains_max_steps_and_saves_a_checkpoint_that_loads(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    no_data = tmp_path / "no-data"
    config = shipped_config(
        "ijepa/configs/cifar10_IJEPA.yaml",
        {
            "runtime": {"device": "cpu"},
            "data": {"data_dir": str(no_data), "batch_size": 4, "num_workers": 0, "fake_data": True},
            "model": {
                "embedding_dimension": 16,
                "depth": 1,
                "num_heads": 2,
                "predictor_dimension": 16,
                "predictor_depth": 1,
            },
            "optimization": {"max_steps": STEPS},
            "logging": {"checkpoint": str(tmp_path / "ijepa.pt"), "log_every": 1},
        },
    )
    built = record_builds(monkeypatch, ijepa_train, "IJEPA")

    model = ijepa_train.train(config)

    assert isinstance(model, IJEPA)
    assert_finite(model)
    checkpoint = load_checkpoint(config["logging"]["checkpoint"], {"model", "epoch", "config"})
    assert checkpoint["epoch"] == 0
    assert checkpoint["config"] == config
    assert same_state(checkpoint["model"], model.state_dict())
    IJEPA(**config["model"]).load_state_dict(checkpoint["model"], strict=True)
    assert_trained_with_ema(model, start=built[0][1], end=checkpoint["model"])
    steps = logged_steps(capsys.readouterr().out, r"^epoch \d+ step (\d+) loss (\S+) lr (\S+) wd (\S+) emb_std (\S+)$")
    assert len(steps) == STEPS
    assert not no_data.exists()


def test_vjepa_trains_max_steps_on_fake_kinetics_and_saves_a_checkpoint_that_loads(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    no_data = tmp_path / "no-data"
    config = shipped_config(
        "vjepa/configs/kinetics400_VJEPA.yaml",
        {
            "runtime": {"device": "cpu"},
            "data": {"data_dir": str(no_data), "batch_size": 4, "num_workers": 0, "fake_data": True},
            "model": {"num_frames": 4, **TINY_VIDEO_MODEL},
            "optimization": {"epochs": 2, "max_steps": STEPS},
            "logging": {"checkpoint": str(tmp_path / "vjepa.pt"), "log_every": 1},
        },
    )
    built = record_builds(monkeypatch, vjepa_train, "VJEPA")

    model = vjepa_train.train(config)

    assert isinstance(model, VJEPA)
    assert_finite(model)
    checkpoint = load_checkpoint(config["logging"]["checkpoint"], {"model", "epoch", "config"})
    assert checkpoint["epoch"] == 1
    assert checkpoint["config"] == config
    assert same_state(checkpoint["model"], model.state_dict())
    VJEPA(**config["model"]).load_state_dict(checkpoint["model"], strict=True)
    assert_trained_with_ema(model, start=built[0][1], end=checkpoint["model"])
    steps = logged_steps(capsys.readouterr().out, r"^epoch \d+ step (\d+) loss (\S+) lr (\S+) wd (\S+) emb_std (\S+)$")
    assert len(steps) == STEPS
    assert not no_data.exists()


class VJEPA2Run(NamedTuple):
    config: dict[str, Any]
    models: list[tuple[VJEPA2, State]]
    output: str


@pytest.fixture(scope="module")
def vjepa2_run(tmp_path_factory: pytest.TempPathFactory) -> VJEPA2Run:
    """Both V-JEPA 2 phases, run through main() so its hand-over of weights is the one under test."""

    tmp_path = tmp_path_factory.mktemp("vjepa2")
    phase = {"batch_size": 4, "epochs": 2, "max_steps": STEPS}
    config = shipped_config(
        "vjepa2/configs/kinetics400_VJEPA2.yaml",
        {
            "runtime": {"device": "cpu"},
            "data": {"data_dir": str(tmp_path / "no-data"), "num_workers": 0, "fake_data": True},
            "model": TINY_VIDEO_MODEL,
            "phases": {"pretrain": {"num_frames": 4, **phase}, "cooldown": {"num_frames": 8, **phase}},
            "logging": {"checkpoint": str(tmp_path / "vjepa2_{phase}.pt"), "log_every": 1},
        },
    )
    output = io.StringIO()
    with pytest.MonkeyPatch.context() as monkeypatch, contextlib.redirect_stdout(output):
        built = record_builds(monkeypatch, vjepa2_train, "VJEPA2")
        run_main(monkeypatch, vjepa2_train.main, config, str(tmp_path / "config.yaml"))
    return VJEPA2Run(config, built, output.getvalue())


def test_vjepa2_trains_both_phases_and_the_cooldown_starts_from_the_pretrained_weights(vjepa2_run: VJEPA2Run) -> None:
    config = vjepa2_run.config
    assert [type(model) for model, _ in vjepa2_run.models] == [VJEPA2, VJEPA2]

    checkpoints = {}
    for phase, (model, _) in zip(PHASES, vjepa2_run.models, strict=True):
        assert_finite(model)
        checkpoint = load_checkpoint(
            config["logging"]["checkpoint"].format(phase=phase), {"model", "epoch", "phase", "config"}
        )
        assert checkpoint["phase"] == phase
        assert checkpoint["config"] == config
        assert same_state(checkpoint["model"], model.state_dict())
        num_frames = config["phases"][phase]["num_frames"]
        VJEPA2(**{**config["model"], "num_frames": num_frames}).load_state_dict(checkpoint["model"], strict=True)
        pattern = rf"^\[{phase}\] epoch \d+ step (\d+) loss (\S+) lr (\S+) emb_std (\S+)$"
        assert len(logged_steps(vjepa2_run.output, pattern)) == STEPS
        checkpoints[phase] = checkpoint["model"]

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
    config: dict[str, Any]
    predictor: ACPredictor
    encoder_at_load: State
    predictor_at_birth: State
    output: str


def ac_config(tmp_path: pathlib.Path, encoder_checkpoint: str | None) -> dict[str, Any]:
    return shipped_config(
        "vjepa2/configs/toy_VJEPA2_AC.yaml",
        {
            "encoder_checkpoint": encoder_checkpoint,
            "runtime": {"device": "cpu"},
            "data": {"num_episodes": AC_EPISODES, "num_frames": 4, "batch_size": AC_BATCH},
            "model": TINY_VIDEO_MODEL,
            "optimization": {"epochs": AC_EPOCHS},
            "logging": {"checkpoint": str(tmp_path / "vjepa2_ac.pt"), "log_every": 1},
        },
    )


def train_ac_recorded(config: dict[str, Any]) -> ACRun:
    output = io.StringIO()
    with pytest.MonkeyPatch.context() as monkeypatch, contextlib.redirect_stdout(output):
        encoders = record_builds(monkeypatch, train_ac, "load_frozen_encoder")
        predictors = record_builds(monkeypatch, train_ac, "ACPredictor")
        predictor = train_ac.train(config)
    return ACRun(config, predictor, encoders[0][1], predictors[0][1], output.getvalue())


def assert_ac_run_trained_only_the_predictor(run: ACRun) -> None:
    model_config = run.config["model"]
    assert isinstance(run.predictor, ACPredictor)
    assert_finite(run.predictor)
    checkpoint = load_checkpoint(run.config["logging"]["checkpoint"], {"predictor", "encoder", "epoch", "config"})
    assert checkpoint["epoch"] == AC_EPOCHS - 1
    assert checkpoint["config"] == run.config
    assert same_state(checkpoint["predictor"], run.predictor.state_dict())

    fresh = ACPredictor(
        model_config["image_size"] // model_config["patch_size"],
        embedding_dimension=model_config["embedding_dimension"],
        predictor_dimension=model_config["predictor_dimension"],
        depth=model_config["predictor_depth"],
        num_heads=model_config["num_heads"],
    )
    fresh.load_state_dict(checkpoint["predictor"], strict=True)
    train_ac.load_frozen_encoder(None, model_config).load_state_dict(checkpoint["encoder"], strict=True)

    for name, _ in run.predictor.named_parameters():
        assert not torch.equal(checkpoint["predictor"][name], run.predictor_at_birth[name]), f"{name} did not train"
    assert same_state(checkpoint["encoder"], run.encoder_at_load), "the frozen encoder changed during training"

    pattern = r"^epoch \d+ step (\d+) loss (\S+) \(teacher (\S+), rollout (\S+)\) lr (\S+)$"
    assert len(logged_steps(run.output, pattern)) == AC_EPOCHS * AC_EPISODES // AC_BATCH


@pytest.fixture(scope="module")
def ac_run(tmp_path_factory: pytest.TempPathFactory) -> ACRun:
    """V-JEPA 2-AC trained on a random frozen encoder."""

    return train_ac_recorded(ac_config(tmp_path_factory.mktemp("vjepa2_ac"), encoder_checkpoint=None))


def test_vjepa2_ac_with_a_random_encoder_trains_the_predictor_and_leaves_the_encoder_untouched(ac_run: ACRun) -> None:
    assert_ac_run_trained_only_the_predictor(ac_run)


def test_vjepa2_ac_loads_the_target_encoder_from_a_vjepa2_checkpoint(
    tmp_path: pathlib.Path, vjepa2_run: VJEPA2Run
) -> None:
    encoder_checkpoint = vjepa2_run.config["logging"]["checkpoint"].format(phase="cooldown")

    run = train_ac_recorded(ac_config(tmp_path, encoder_checkpoint))

    assert_ac_run_trained_only_the_predictor(run)
    vjepa2_weights = torch.load(encoder_checkpoint, map_location="cpu")["model"]
    assert same_state(run.encoder_at_load, sub_state(vjepa2_weights, "target_encoder."))


def test_plan_runs_episodes_from_the_ac_checkpoint_within_the_action_limit(
    ac_run: ACRun, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = override(
        ac_run.config, {"planning": {"episodes": 2, "max_steps": 2, "samples": 8, "topk": 2, "iterations": 2}}
    )
    plan_config = config["planning"]

    run_main(monkeypatch, plan.main, config, str(tmp_path / "plan.yaml"))

    output = capsys.readouterr().out
    episodes = re.findall(r"^episode (\d+): distance to goal (\S+) -> (\S+)$", output, re.MULTILINE)
    assert [int(index) for index, _, _ in episodes] == list(range(plan_config["episodes"]))
    # The disc moves at most MAX_STEP per axis per executed action; distances are printed to 3 decimals.
    reach = plan_config["max_steps"] * toy_env.MAX_STEP * math.sqrt(2) + 1e-3
    for _, start, end in episodes:
        assert 0 <= float(start) <= math.sqrt(2)
        assert 0 <= float(end) <= math.sqrt(2)
        assert abs(float(end) - float(start)) <= reach
    assert re.search(r"^mean distance \S+ -> \S+; reached \(< 0\.1\): \d+%$", output, re.MULTILINE)


def test_vjepa2_ac_stops_at_max_steps(tmp_path: pathlib.Path) -> None:
    config = override(ac_config(tmp_path, None), {"optimization": {"max_steps": 2}})

    run = train_ac_recorded(config)

    assert re.findall(r"^epoch \d+ step (\d+) ", run.output, re.MULTILINE) == ["0", "1"]
    assert pathlib.Path(config["logging"]["checkpoint"]).exists()


def test_cem_refuses_a_single_elite_plan() -> None:
    nothing = torch.empty(0)
    with pytest.raises(ValueError, match="planning.topk"):
        plan.cem(
            cast(ACPredictor, None),
            nothing,
            nothing,
            nothing,
            horizon=2,
            samples=8,
            topk=1,
            iterations=1,
            momentum_mean=0.0,
            momentum_std=0.0,
        )
