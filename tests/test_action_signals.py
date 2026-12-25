"""The signals of the methods that read actions: by hand, on trained models and against the rollout evaluation."""

import pathlib
import sys
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import nn

from jepa_playground import losses, run, variants
from jepa_playground.data import normalised
from jepa_playground.data.episodes import Episodes
from jepa_playground.envs import toy_world
from jepa_playground.eval import __main__ as eval_cli
from jepa_playground.eval import world
from jepa_playground.predictor import NoPredictor
from jepa_playground.variants.lewm import train as lewm_train
from jepa_playground.variants.lewm.model import LeWM
from jepa_playground.variants.vjepa2.model_ac import VJEPA2AC
from jepa_playground.views import Batch
from jepa_playground.world_model import channels_first
from tests.conftest import as_overrides, randomise, shipped_config
from tests.test_bench import tiny_config
from tests.test_signals import build, records
from tests.test_train_smoke import AC_CONFIG, ACTION_SIGNALS, LEWM_CONFIG, same_state

CPU = torch.device("cpu")


class Predicts(nn.Module):
    """A predictor that gives what function(context, conditioning) returns."""

    def __init__(self, function: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> None:
        super().__init__()
        self.function = function

    def forward(self, context: torch.Tensor, positions: Any = None, conditioning: Any = None) -> torch.Tensor:
        return self.function(context, conditioning)


def test_the_signals_of_lewm_worked_out_by_hand() -> None:
    # each window moves by its action at every step, and the model predicts 1 too far.
    model = LeWM(nn.Identity(), nn.Identity(), Predicts(lambda x, actions: x + actions + 1), 1, 2, action_block=1)
    actions = torch.tensor([1.0, 2.0, -1.0]).view(3, 1, 1) * torch.arange(1, 7).view(1, 6, 1)
    positions = actions.cumsum(dim=1) - actions
    actions[:, -1] = torch.nan  # an episode's last step has none

    windows = {"action": actions, "other_action": actions.roll(1, dims=0)}
    metrics = world.action_metrics(model, windows, 3, CPU, latents=positions)
    more = world.action_metrics(model, windows, 3, CPU, latents=positions, full=True)

    assert {name: more.pop(name) for name in metrics} == metrics
    # the windows move by 1, 2 and -1 times 1, 3, 6, 10 and 15 in all, and the mean square of 1, 2 and -1 is 2.
    copies = {f"rollout_copy_mse_h{h}": 2 * moved**2 for h, moved in enumerate((1, 3, 6, 10, 15), 1)}
    assert more == pytest.approx({"rollout_mse_h2": 4, "rollout_mse_h4": 16, **copies})
    assert metrics == pytest.approx(
        {
            "true_action_loss": 1,
            # the windows are given -1, 1 and 2 for the first step and so miss it by -2 + 1, -1 + 1 and 3 + 1.
            # for the second they are given -2, 2 and 4 and miss it by -4 + 1, -2 + 1 and 6 + 1.
            "shuffled_action_loss": (1 + 0 + 16 + 9 + 1 + 49) / 6,
            # every step of a rollout adds 1 to the distance.
            "rollout_mse_h1": 1,
            "rollout_mse_h3": 9,
            "rollout_mse_h5": 25,
        }
    )


def test_the_signals_of_the_action_conditioned_vjepa2_worked_out_by_hand() -> None:
    def turn(frames: torch.Tensor, conditioning: torch.Tensor) -> torch.Tensor:
        return torch.where(conditioning.sum(dim=-1)[..., None, None] > 0, frames, -frames)

    model = VJEPA2AC(nn.Identity(), Predicts(turn), torch.add, 1, losses.l1)  # type: ignore[arg-type]
    up, down = [1.0, -1.0], [-1.0, 1.0]  # layer norm keeps both
    tokens = torch.tensor([[up, up], [up, down], [down, up]]).view(3, 2, 1, 2)
    states = torch.tensor([0.5, 0.5, -0.5]).view(3, 1, 1).repeat(1, 2, 1)
    actions = torch.tensor([[1.0, torch.nan], [-1.0, torch.nan], [0.1, torch.nan]]).unsqueeze(-1)

    windows = {"action": actions, "other_action": actions.roll(1, dims=0), "proprio": states}
    metrics = world.action_metrics(model, windows, 2, CPU, latents=tokens)

    # given 0.1, 1 and -1 but their own frames and states, only the second window turns the wrong way and misses by 2.
    # The teacher-forced term and the rollout of one step are the same here, and the loss is their sum.
    expected = {"true_action_loss": 0, "shuffled_action_loss": 2 * 2 / 3, "rollout_mse_h1": 0}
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


@pytest.mark.parametrize(
    ("length", "steps", "horizons", "warning"),
    [
        (32, 6, [1, 3, 5], None),
        (4, 4, [1, 3], "no rollout error is logged beyond 3 actions"),
        (2, None, [], "No window of 3 steps"),
    ],
)
def test_short_episodes_leave_out_the_long_horizons_and_then_the_signals_and_the_run_says_so(
    length: int, steps: int | None, horizons: list[int], warning: str | None, caplog: pytest.LogCaptureFixture
) -> None:
    made = toy_world.episodes(4, length, seed=1)

    windows = world.logged_windows(lambda steps: Episodes.from_episodes(made, steps), 3, 64)

    assert warning in caplog.text if warning else not caplog.messages
    if steps is None:
        assert windows is None
        return
    assert windows is not None and windows["pixels"].shape[:2] == (
        min(64, 4 * (length - steps + 1)),
        steps,
    )
    model = VJEPA2AC(nn.Identity(), NoPredictor(), toy_world.step, 1, losses.l1)  # type: ignore[arg-type]
    metrics = world.action_metrics(model, windows, 3, CPU, latents=torch.randn(len(windows["action"]), steps, 1, 2))
    assert [name for name in metrics if "rollout" in name] == [f"rollout_mse_h{h}" for h in horizons]


def marked_episodes(lengths: list[int]) -> list[dict[str, torch.Tensor]]:
    """Episodes whose every action is their number."""

    return [
        {"action": torch.full((length, 1), float(number)), "pixels": torch.zeros(length, 1, 1, 3, dtype=torch.uint8)}
        for number, length in enumerate(lengths)
    ]


# in the last two one episode has nearly all the windows, so all four drawn are of it.
@pytest.mark.parametrize("lengths", [[9, 9, 9], [200, 6], [6, 200]])
def test_each_window_is_given_the_actions_of_another_episode_whenever_there_are_two(lengths: list[int]) -> None:
    made = marked_episodes(lengths)
    stream = torch.get_rng_state()

    windows, again = (world.logged_windows(lambda steps: Episodes.from_episodes(made, steps), 3, 4) for _ in range(2))

    assert windows is not None and again is not None and len(windows["action"]) == 4
    assert (windows["other_action"] != windows["action"]).all()
    assert torch.equal(windows["other_action"], again["other_action"])
    assert torch.equal(torch.get_rng_state(), stream)
    if 200 in lengths:
        assert len(windows["action"].unique()) == 1


def test_shorter_windows_are_used_if_only_one_episode_is_long_enough_for_the_longest_horizon() -> None:
    made = marked_episodes([9, 4])

    windows = world.logged_windows(lambda steps: Episodes.from_episodes(made, steps), 3, 4)

    assert windows is not None and windows["action"].shape[1] == 4
    assert (windows["other_action"] != windows["action"]).all()


def test_a_single_held_out_episode_leaves_out_the_shuffled_loss_alone_and_the_run_says_so(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = tiny_config("vjepa2_ac", tmp_path / "no-data")
    config["data"]["held_out_episodes"] = 1
    config["optimization"].update(max_steps=2)

    variants.METHODS["vjepa2_ac"].train(config)  # type: ignore[misc]

    assert len([message for message in caplog.messages if "all of one episode" in message]) == 1
    for reading in records(config):
        assert ACTION_SIGNALS - reading.keys() == {"shuffled_action_loss"}


def test_a_predictor_that_reads_no_actions_has_no_action_signals_and_the_run_says_so_once(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = tiny_config("lewm", tmp_path / "no-data")
    config["model"]["predictor"] = "none"
    config["optimization"].update(max_steps=3)
    config["logging"]["diagnostics_every"] = 1

    variants.METHODS["lewm"].train(config)  # type: ignore[misc]

    assert len(records(config)) == 3 and not any(ACTION_SIGNALS & reading.keys() for reading in records(config))
    assert len([message for message in caplog.messages if "the action signals are not logged" in message]) == 1


def training_loss(variant: str, model: Any, data: dict[str, torch.Tensor], actions: str, steps: int) -> float:
    """The prediction loss the method's training step gives the first steps of windows with one of their actions."""

    frames, taken = normalised(channels_first(data["pixels"][:, :steps])), data[actions][:, :steps]
    columns = [taken] if variant == "lewm" else [taken, data["proprio"][:, :steps]]
    batch = Batch(frames, None, [], torch.cat(columns, dim=-1)[:, :-1])
    module: Any = sys.modules[variants.METHODS[variant].build.__module__]
    terms = module.training_step(model.eval(), batch, 0)
    return float(terms["prediction_loss" if variant == "lewm" else "loss"])


def loss_config(variant: str, tmp_path: pathlib.Path) -> dict[str, Any]:
    """A tiny config whose loss is none of the defaults of the code."""

    config = tiny_config(variant, tmp_path / "no-data")
    if variant == "lewm":
        config["loss"].update(prediction="smooth_l1", target="stopgrad", target_normalization="layer_norm")
    else:
        config["views"]["num_frames"] = 6
        config["loss"].update(prediction="mse", rollout_steps=2)
    return config


@pytest.mark.parametrize("variant", ["lewm", "vjepa2_ac"])
@torch.no_grad()
def test_the_action_losses_are_exactly_the_loss_of_a_training_step_on_the_same_windows(
    variant: str, tmp_path: pathlib.Path
) -> None:
    config = loss_config(variant, tmp_path)
    module: Any = sys.modules[variants.METHODS[variant].build.__module__]
    model = module.build(config, CPU)[0]
    randomise(model.predictor)
    if variant == "lewm":
        # far from 0 and 1, so that actions left in environment units would show.
        model.action_mean.fill_(0.7)
        model.action_std.fill_(3.0)
    steps = 4 if variant == "lewm" else 6
    frameskip = config["data"].get("frameskip", 1)
    windows = world.logged_windows(lambda _: module.held_out_episodes(config, steps, frameskip), steps, 16)
    assert windows is not None

    metrics = world.action_metrics(model, windows, steps, CPU)

    assert metrics["true_action_loss"] == training_loss(variant, model, windows, "action", steps)
    assert metrics["shuffled_action_loss"] == training_loss(variant, model, windows, "other_action", steps)
    assert metrics["shuffled_action_loss"] != metrics["true_action_loss"]


@pytest.mark.parametrize("variant", ["lewm", "vjepa2_ac"])
def test_a_run_logs_the_loss_of_windows_as_long_as_those_it_trains_on(variant: str, tmp_path: pathlib.Path) -> None:
    config = loss_config(variant, tmp_path)
    config["optimization"].update(max_steps=3, start_lr=1e-2, lr=1e-2)
    method = variants.METHODS[variant]
    method.train(config)  # type: ignore[misc]

    module: Any = sys.modules[method.build.__module__]
    model = module.load_world_model(config, torch.load(run.run_dir(config) / "ckpt.pt"), CPU)
    frameskip = config["data"].get("frameskip", 1)
    windows = world.logged_windows(lambda _: module.held_out_episodes(config, 6, frameskip), 6, module.ACTION_WINDOWS)
    assert windows is not None
    logged = records(config)[-1]
    steps = 4 if variant == "lewm" else 6
    for name, actions in (("true_action_loss", "action"), ("shuffled_action_loss", "other_action")):
        assert logged[name] == pytest.approx(training_loss(variant, model, windows, actions, steps), rel=1e-5)


@pytest.mark.parametrize(
    ("variant", "overrides", "horizon"),
    [("lewm", {}, 5), ("vjepa2_ac", {}, 5), ("vjepa2_ac", {"num_frames": 8}, 7)],  # windows of 6, 6 and 8 steps
)
def test_the_logged_rollout_error_is_that_of_the_rollout_evaluation_on_the_same_weights_and_windows(
    variant: str, overrides: dict[str, int], horizon: int, tmp_path: pathlib.Path
) -> None:
    config = tiny_config(variant, tmp_path / "no-data")
    config["views"].update(overrides)
    config["optimization"].update(max_steps=3, start_lr=1e-2, lr=1e-2)
    variants.METHODS[variant].train(config)  # type: ignore[misc]

    module: Any = sys.modules[variants.METHODS[variant].build.__module__]
    settings = eval_cli.world_settings("rollout", [f"horizon={horizon}", f"windows={module.ACTION_WINDOWS}"])
    evaluated = eval_cli.world_task(run.run_dir(config), "rollout", settings, CPU)["metrics"]

    logged = records(config)[-1]
    for h in world.LOGGED_HORIZONS:
        assert logged[f"rollout_mse_h{h}"] == pytest.approx(evaluated[f"mse_h{h}"], rel=1e-5)
    assert len({evaluated[f"mse_h{h}"] for h in range(1, horizon + 1)}) == horizon


@pytest.mark.parametrize(("variant", "horizon"), [("lewm", 5), ("vjepa2_ac", 7)])
def test_full_diagnostics_log_every_rollout_length_the_windows_hold_and_what_no_change_would_score(
    variant: str, horizon: int, tmp_path: pathlib.Path
) -> None:
    config = tiny_config(variant, tmp_path / "no-data")
    if variant == "vjepa2_ac":
        config["views"]["num_frames"] = 8
    config["optimization"].update(max_steps=3, start_lr=1e-2, lr=1e-2)
    config["logging"]["diagnostics"] = "full"
    variants.METHODS[variant].train(config)  # type: ignore[misc]

    module: Any = sys.modules[variants.METHODS[variant].build.__module__]
    settings = eval_cli.world_settings("rollout", [f"horizon={horizon}", f"windows={module.ACTION_WINDOWS}"])
    evaluated = eval_cli.world_task(run.run_dir(config), "rollout", settings, CPU)["metrics"]

    logged = {name: value for name, value in records(config)[-1].items() if name.startswith("rollout_")}
    assert logged.pop("rollout_loss_predictor_grad_norm", None) is not None or variant == "lewm"
    assert logged == pytest.approx({f"rollout_{name}": value for name, value in evaluated.items()}, rel=1e-5)


class Blind(nn.Module):
    """A predictor given zeros for the action, the first columns of the conditioning."""

    def __init__(self, predictor: nn.Module, action_columns: int) -> None:
        super().__init__()
        self.predictor = predictor
        self.action_columns = action_columns

    def forward(self, context: torch.Tensor, positions: Any = None, conditioning: Any = None) -> torch.Tensor:
        seen = torch.arange(conditioning.size(-1)) >= self.action_columns
        predicted: torch.Tensor = self.predictor(context, conditioning=conditioning * seen)
        return predicted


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
                **{"projector_hidden": [64], "projector_dimension": 32, "predictor_depth": 2, "predictor_num_heads": 2},
                **{"predictor_head_dimension": 16, "predictor_mlp_dimension": 64, "predictor_output_hidden": 64},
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
        model.predictor = Blind(model.predictor, action_columns=2)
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
