"""The signals of the methods that read actions: by hand and on trained models."""

import pathlib
import sys
from typing import Any

import pytest
import torch
from torch import nn

from jepa_playground import losses, variants
from jepa_playground.data.episodes import Episodes
from jepa_playground.envs import toy_world
from jepa_playground.eval import world
from jepa_playground.variants.lewm import train as lewm_train
from jepa_playground.variants.lewm.model import LeWM
from jepa_playground.variants.vjepa2.model_ac import VJEPA2AC
from tests.conftest import as_overrides, shipped_config
from tests.test_bench import tiny_config
from tests.test_signals import build, records
from tests.test_train_smoke import AC_CONFIG, LEWM_CONFIG, same_state

CPU = torch.device("cpu")


def test_the_signals_of_lewm_worked_out_by_hand() -> None:
    encoder = nn.Identity()
    encoder.class_token = True  # type: ignore[assignment]
    model = LeWM(encoder, 1, 1, history_size=2, predictor_depth=1, action_block=1)
    # each window moves by its action at every step, and the model predicts 1 too far.
    model.embed_actions = lambda actions: actions  # type: ignore[method-assign]
    model.predict = lambda latents, actions: latents + actions + 1  # type: ignore[method-assign]
    actions = torch.tensor([1.0, 2.0, -1.0]).view(3, 1, 1) * torch.arange(1, 7).view(1, 6, 1)
    positions = actions.cumsum(dim=1) - actions
    actions[:, -1] = torch.nan  # an episode's last step has none

    metrics = world.action_metrics(model, {"action": actions}, 3, CPU, latents=positions)

    assert metrics == pytest.approx(
        {
            "true_action_loss": 1,
            # the windows are given -1, 1 and 2 for the first step and so miss it by -2 + 1, -1 + 1 and 3 + 1.
            # for the second they are given -2, 2 and 4 and miss it by -4 + 1, -2 + 1 and 6 + 1.
            "shuffled_action_loss": (1 + 0 + 16 + 9 + 1 + 49) / 6,
        }
    )


def test_the_signals_of_the_action_conditioned_vjepa2_worked_out_by_hand() -> None:
    def turn(frames: torch.Tensor, actions: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        return torch.where((states + actions).unsqueeze(-1) > 0, frames, -frames)

    model = VJEPA2AC(nn.Identity(), nn.Module(), torch.add, 1, losses.l1)  # type: ignore[arg-type]
    model.predictor.forward = turn  # type: ignore[method-assign]
    up, down = [1.0, -1.0], [-1.0, 1.0]  # layer norm keeps both
    tokens = torch.tensor([[up, up], [up, down], [down, up]]).view(3, 2, 1, 2)
    states = torch.tensor([0.5, 0.5, -0.5]).view(3, 1, 1).repeat(1, 2, 1)
    actions = torch.tensor([[1.0, torch.nan], [-1.0, torch.nan], [0.1, torch.nan]]).unsqueeze(-1)

    metrics = world.action_metrics(model, {"action": actions, "proprio": states}, 2, CPU, latents=tokens)

    # given 0.1, 1 and -1 but their own frames and states, only the second window turns the wrong way and misses by 2.
    # The teacher-forced term and the rollout of one step are the same here, and the loss is their sum.
    expected = {"true_action_loss": 0, "shuffled_action_loss": 2 * 2 / 3}
    assert metrics == pytest.approx(expected, abs=1e-4)


def test_the_signals_are_measured_in_eval_mode_and_leave_the_model_and_the_random_stream_alone(
    tmp_path: pathlib.Path,
) -> None:
    model = build("lewm", None, tmp_path)[0]  # has dropout and batch norm
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))
    config = tiny_config("lewm", tmp_path / "no-data")
    windows = world.logged_windows(lambda steps: lewm_train.diagnosed_episodes(config, steps), 4, 64)
    assert windows is not None
    before, stream = {name: value.clone() for name, value in model.state_dict().items()}, torch.get_rng_state()

    trains = world.action_metrics(model.train(), windows, 4, CPU)

    assert all(module.training for module in model.modules())
    assert same_state(model.state_dict(), before) and torch.equal(torch.get_rng_state(), stream)
    assert trains == world.action_metrics(model.eval(), windows, 4, CPU)
    assert trains["shuffled_action_loss"] != trains["true_action_loss"]


def test_a_run_with_no_two_windows_held_out_has_no_action_signals_and_says_so(caplog: pytest.LogCaptureFixture) -> None:
    made = toy_world.episodes(4, 2, seed=1)

    assert world.logged_windows(lambda steps: Episodes.from_episodes(made, steps), 3, 64) is None
    assert "No two windows of 3 steps" in caplog.text


def ignore_actions(module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    return inputs[0], torch.zeros_like(inputs[1]), *inputs[2:]


def colours(states: torch.Tensor, background: torch.Tensor) -> torch.Tensor:
    """Draws each state [..., 2] as a frame [..., 3, SIZE, SIZE] of one colour, so a move changes all of it."""

    colour = torch.cat([states, torch.full_like(states[..., :1], 0.5)], dim=-1)
    return colour[..., None, None].expand(*colour.shape, toy_world.SIZE, toy_world.SIZE)


TOY_RUNS: dict[str, tuple[str, dict[str, Any]]] = {
    "lewm": (
        LEWM_CONFIG,
        {
            "data": {"fake_data": True, "frameskip": 1, "num_workers": 0, "batch_size": 32},
            "model": {
                **{"image_size": 64, "patch_size": 16, "embedding_dimension": 32, "depth": 1, "num_heads": 2},
                **{"projector_hidden": 64, "predictor_depth": 2, "predictor_heads": 2},
                **{"predictor_head_dimension": 16, "predictor_mlp_dimension": 64},
            },
            "optimization": {"lr": 1e-3},
        },
    ),
    "vjepa2_ac": (
        AC_CONFIG,
        {
            "encoder_checkpoint": None,
            "data": {"num_episodes": 512, "held_out_episodes": 20, "batch_size": 16},
            "model": {
                **{"patch_size": 16, "embedding_dimension": 32, "depth": 1, "num_heads": 2},
                **{"predictor_dimension": 64, "predictor_depth": 2, "predictor_num_heads": 2},
            },
            "optimization": {"lr": 1e-3},
        },
    ),
}


@pytest.mark.parametrize("variant", TOY_RUNS)
def test_shuffled_actions_cost_a_trained_model_a_lot_and_one_blind_to_actions_nothing(
    variant: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(toy_world, "MAX_STEP", 0.5)
    monkeypatch.setattr(toy_world, "draw", colours)
    made = toy_world.episodes(100, 32, seed=3)
    monkeypatch.setattr(
        lewm_train, "all_episodes", lambda _, steps, frameskip, keys: Episodes.from_episodes(made, steps, frameskip)
    )
    module = sys.modules[variants.METHODS[variant].build.__module__]
    build_seeing = module.build  # type: ignore[attr-defined]

    def build_blind(*args: Any) -> tuple[Any, ...]:
        model, *rest = build_seeing(*args)
        model.predictor.register_forward_pre_hook(ignore_actions)
        return model, *rest

    path, values = TOY_RUNS[variant]

    def last(name: str) -> dict[str, float]:
        common = {"runtime": {"device": "cpu"}, "run": {"dir": str(tmp_path), "name": name}}
        steps = {"optimization": {**values["optimization"], "epochs": 100, "max_steps": 100}}
        config = shipped_config(path, as_overrides({**values, **common, **steps, "logging": {"diagnostics_every": 99}}))
        module.train(config)  # type: ignore[attr-defined]
        return records(config)[-1]

    seeing = last("seeing")
    monkeypatch.setattr(module, "build", build_blind)
    blind = last("blind")

    assert blind["shuffled_action_loss"] == pytest.approx(blind["true_action_loss"], rel=1e-6)
    # over 10 seeds shuffling multiplies the loss by 3.1 to 14 for LeWM and by 1.9 to 3.5 for V-JEPA 2-AC.
    assert seeing["shuffled_action_loss"] > 1.5 * seeing["true_action_loss"]
    assert seeing["true_action_loss"] < 0.85 * blind["true_action_loss"]
