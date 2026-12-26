"""What each method trains with: its learning rate, weight decay, clipped gradients and action statistics."""

import pathlib
from typing import Any, NamedTuple

import pytest
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

from jepa_playground import run
from jepa_playground.jepa import JEPA
from jepa_playground.variants.lewm import train as lewm_train
from tests.conftest import shipped_config
from tests.test_resume import SCRIPTS


class Step(NamedTuple):
    """What the optimiser held when it took a step."""

    learning_rates: set[float]
    weight_decays: set[float]  # of the parameters with two dimensions or more
    bias_and_norm_decays: set[float]
    betas: set[tuple[float, float]]
    gradient_norm: float


def train(method: str, tmp_path: pathlib.Path, overrides: str) -> tuple[dict[str, Any], list[Step]]:
    """Trains a method on fake data and returns its config and every step its optimiser took."""

    module, config_path, small = SCRIPTS[method]
    config = shipped_config(config_path, [*small(tmp_path), *overrides.split()])
    steps = []

    def record(optimizer: torch.optim.Optimizer, *_: Any) -> None:
        held = [(group, parameter) for group in optimizer.param_groups for parameter in group["params"]]
        gradients = [parameter.grad for _, parameter in held if parameter.grad is not None]
        steps.append(
            Step(
                {group["lr"] for group, _ in held},
                {group["weight_decay"] for group, parameter in held if parameter.ndim > 1},
                {group["weight_decay"] for group, parameter in held if parameter.ndim == 1},
                {group["betas"] for group, _ in held},
                torch.nn.utils.get_total_norm(gradients).item(),
            )
        )

    hook = register_optimizer_step_pre_hook(record)
    try:
        module.train(config)
    finally:
        hook.remove()
    return config, steps


FOUR_STEPS = "optimization.max_steps=4 optimization.warmup_fraction=0.5"
# test_train_smoke.py checks the cosine that the weight decay of these two follows.
FLAT_DECAY = "optimization.final_weight_decay=0.1"


@pytest.mark.parametrize(
    ("method", "overrides", "learning_rates", "decays_biases_and_norms"),
    [
        ("ijepa", f"{FOUR_STEPS} {FLAT_DECAY}", [2, 5, 8, 6], False),
        # the warmup is half of these 4 steps, the cosine that of a run of 6: a quarter of the way down at the last.
        (
            "vjepa",
            f"{FOUR_STEPS} {FLAT_DECAY} optimization.schedule_scale=1.5",
            [2, 5, 8, 4 + 2 * (1 + 0.5**0.5)],
            False,
        ),
        (
            "vjepa2",
            "phases.pretrain.max_steps=4 phases.pretrain.warmup_fraction=0.5 phases.cooldown.max_steps=2",
            [2, 5, 8, 8, 8, 6],
            False,
        ),
        (
            "vjepa2_ac",
            "optimization.max_steps=4 optimization.warmup_fraction=0.25 optimization.decay_fraction=0.5",
            [2, 8, 8, 6],
            False,
        ),
        ("lejepa", FOUR_STEPS, [2, 5, 8, 6], True),
        ("lewm", FOUR_STEPS, [2, 5, 8, 6], True),
    ],
)
def test_each_step_has_the_learning_rate_and_weight_decay_of_the_methods_schedule(
    method: str, overrides: str, learning_rates: list[float], decays_biases_and_norms: bool, tmp_path: pathlib.Path
) -> None:
    rates = "optimization.start_lr=2e-4 optimization.lr=8e-4 optimization.final_lr=4e-4 optimization.weight_decay=0.1"
    _, steps = train(method, tmp_path, f"{rates} {overrides}")

    assert [rate for step in steps for rate in step.learning_rates] == pytest.approx([n * 1e-4 for n in learning_rates])
    assert all(step.weight_decays == {0.1} for step in steps)
    assert all(step.bias_and_norm_decays == {0.1 if decays_biases_and_norms else 0.0} for step in steps)
    assert all(step.betas == {(0.9, 0.999)} for step in steps)


def test_vjepa2_moves_its_target_encoder_with_the_momentum_of_the_config(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    momenta: list[float] = []
    monkeypatch.setattr(JEPA, "update_target_encoder", lambda _, momentum: momenta.append(momentum))
    train("vjepa2", tmp_path, "phases.pretrain.max_steps=1 phases.cooldown.max_steps=1 optimization.ema=0.9")

    assert momenta == [0.9, 0.9]


def test_lewm_clips_the_norm_of_its_gradients(tmp_path: pathlib.Path) -> None:
    limit = 1e-3
    _, clipped = train("lewm", tmp_path, f"run.name=clipped optimization.max_steps=2 optimization.grad_clip={limit}")
    _, free = train("lewm", tmp_path, "run.name=free optimization.max_steps=2 optimization.grad_clip=null")

    assert [step.gradient_norm for step in clipped] == pytest.approx([limit] * 2, rel=1e-2)
    assert all(step.gradient_norm > 2 * limit for step in free)


def test_lewm_saves_the_mean_and_spread_of_the_actions_it_trained_on(tmp_path: pathlib.Path) -> None:
    config, _ = train("lewm", tmp_path, "optimization.max_steps=1")

    model = torch.load(run.run_dir(config) / "ckpt.pt")["model"]
    episodes = lewm_train.fake_episodes(config, lewm_train.FAKE_EPISODES, seed=0)
    actions = torch.cat([episode["action"] for episode in episodes])
    frameskip = config["data"]["frameskip"]
    torch.testing.assert_close(model["action_mean"], actions.mean(dim=0).repeat(frameskip))
    torch.testing.assert_close(model["action_std"], actions.std(dim=0).repeat(frameskip))
