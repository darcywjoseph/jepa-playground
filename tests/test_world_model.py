"""The world-model interface on V-JEPA 2-AC: what a rollout predicts, what it costs and what it is independent of."""

import pathlib

import pytest
import torch

from jepa_playground.data import normalised, to_pixels
from jepa_playground.envs import toy_world
from jepa_playground.predictor import BlockCausalPredictor
from jepa_playground.variants.vjepa2 import train_ac
from jepa_playground.variants.vjepa2.model_ac import predict_frames
from jepa_playground.world_model import WorldModel
from tests.conftest import assert_each_action_matters, randomise
from tests.test_bench import tiny_config

CPU = torch.device("cpu")
ENVIRONMENTS, SAMPLES, HORIZON = 2, 3, 2


def build(tmp_path: pathlib.Path) -> tuple[train_ac.VJEPA2AC, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A tiny model with the latents and states of two environments' current frames and candidate actions for each."""

    torch.manual_seed(0)
    model = train_ac.build(tiny_config("vjepa2_ac", tmp_path), CPU)[0]
    randomise(model.predictor)
    states = toy_world.MARGIN + torch.rand(ENVIRONMENTS, 1, 2) * (1 - 2 * toy_world.MARGIN)
    latents = model.encode(toy_world.render(states, toy_world.random_background(torch.Generator().manual_seed(0))))
    actions = (torch.rand(ENVIRONMENTS, SAMPLES, HORIZON, 2) * 2 - 1) * toy_world.MAX_STEP
    return model, latents, states, actions


def test_vjepa2_ac_trains_on_episodes_of_its_seed_and_never_on_the_held_out_ones(tmp_path: pathlib.Path) -> None:
    config = tiny_config("vjepa2_ac", tmp_path)
    config["data"] = {**config["data"], "held_out_episodes": 6, "held_out_frames": 4}

    def starts(seed: int) -> set[tuple[float, ...]]:
        dataset = train_ac.build({**config, "run": {**config["run"], "seed": seed}}, CPU)[2].dataset
        return {tuple(dataset[index]["state"][0].tolist()) for index in range(6)}  # type: ignore[arg-type]

    held_out = train_ac.held_out_episodes(config, 4)
    held_out_starts = {tuple(held_out[index]["state"][0].tolist()) for index in range(len(held_out))}
    by_seed = [starts(seed) for seed in range(3)]

    assert all(not seed_starts & held_out_starts for seed_starts in by_seed)
    assert not by_seed[0] & by_seed[1] and not by_seed[1] & by_seed[2] and not by_seed[0] & by_seed[2]


def test_each_row_of_a_vjepa2_ac_batch_is_the_action_and_state_that_lead_to_the_next_frame(
    tmp_path: pathlib.Path,
) -> None:
    config = tiny_config("vjepa2_ac", tmp_path)

    batch = next(iter(train_ac.build(config, CPU)[2]))
    actions, states = train_ac.actions_and_states(batch)

    assert batch.inputs.shape == (2, 4, 3, toy_world.SIZE, toy_world.SIZE)
    assert actions.shape == states.shape == (2, 3, 2)
    assert torch.equal(toy_world.step(states, actions)[:, :-1], states[:, 1:])
    # the disc is the only thing this red, and its pixels average to where it is.
    red = to_pixels(batch.inputs)[:, :, 0] > 0.8
    pixel = (torch.arange(toy_world.SIZE) + 0.5) / toy_world.SIZE
    count = red.sum(dim=(-2, -1))
    drawn = torch.stack([(red.sum(dim=-2) * pixel).sum(-1) / count, (red.sum(dim=-1) * pixel).sum(-1) / count], dim=-1)
    torch.testing.assert_close(drawn[:, :-1], states, atol=0.01, rtol=0)
    torch.testing.assert_close(drawn[:, 1:], toy_world.step(states, actions), atol=0.01, rtol=0)


def test_vjepa2_ac_normalises_windows_of_whole_numbers(tmp_path: pathlib.Path) -> None:
    model, _, loader = train_ac.build(tiny_config("vjepa2_ac", tmp_path), CPU)
    batch = next(iter(loader))
    whole = (to_pixels(batch.inputs) * 255).round().byte()

    losses = [
        train_ac.training_step(model, batch._replace(inputs=frames), 0)["loss"].item()
        for frames in (whole, normalised(whole))
    ]

    assert losses[0] == losses[1]


def test_vjepa2_ac_is_a_world_model_whose_rollout_feeds_each_prediction_back_in(tmp_path: pathlib.Path) -> None:
    model, latents, states, actions = build(tmp_path)
    assert isinstance(model, WorldModel)
    assert latents.shape[:2] == (ENVIRONMENTS, 1) and latents.ndim == 4
    assert_each_action_matters(lambda taken: model.rollout(latents, taken, states), actions)

    predicted = model.rollout(latents, actions, states)
    assert predicted.shape == (ENVIRONMENTS, SAMPLES, HORIZON, *latents.shape[2:])

    first_action = actions[1, 2, :1][None]  # [1, 1, 2]
    first = predict_frames(model.predictor, latents[1:], first_action, states[1:])
    torch.testing.assert_close(predicted[1, 2, 0], first[0, 0], atol=1e-5, rtol=0)

    moved = torch.cat([states[1:], toy_world.step(states[1:], first_action)], dim=1)
    seen = torch.cat([latents[1:], first], dim=1)
    second = predict_frames(model.predictor, seen, actions[1, 2][None], moved)[:, -1]
    torch.testing.assert_close(predicted[1, 2, 1], second[0], atol=1e-5, rtol=0)


def test_a_rollout_of_one_environment_does_not_depend_on_the_others_or_on_earlier_frames(
    tmp_path: pathlib.Path,
) -> None:
    model, latents, states, actions = build(tmp_path)
    predicted = model.rollout(latents, actions, states)

    alone = model.rollout(latents[:1], actions[:1], states[:1])
    torch.testing.assert_close(predicted[:1], alone, atol=1e-5, rtol=0)

    history = torch.cat([torch.randn_like(latents), latents], dim=1)
    earlier_states = torch.cat([torch.rand_like(states), states], dim=1)
    torch.testing.assert_close(model.rollout(history, actions, earlier_states), predicted, atol=1e-5, rtol=0)


def test_cost_is_the_l1_distance_of_the_last_predicted_frame_to_the_goal() -> None:
    model = train_ac.VJEPA2AC.__new__(train_ac.VJEPA2AC)
    predicted = torch.zeros(1, 2, 3, 4, 5)  # [B, S, H, N, D]
    predicted[0, 1, -1] = 2.0
    predicted[0, 0, 0] = 9.0  # an earlier step, which the cost ignores
    goal = torch.zeros(1, 4, 5)

    assert train_ac.VJEPA2AC.cost(model, predicted, goal).tolist() == [[0.0, 10.0]]


def test_the_cost_of_a_rollout_has_a_gradient_for_every_action(tmp_path: pathlib.Path) -> None:
    model, latents, states, actions = build(tmp_path)
    actions.requires_grad_()

    model.cost(model.rollout(latents, actions, states), torch.zeros_like(latents[:, 0])).sum().backward()

    assert actions.grad is not None and (actions.grad.abs().sum(dim=-1) > 0).all()


@pytest.mark.parametrize("tubelet_size", [1, 2, 4])
def test_vjepa2_ac_encodes_single_frames_whatever_the_encoders_tubelet(
    tubelet_size: int, tmp_path: pathlib.Path
) -> None:
    config = tiny_config("vjepa2_ac", tmp_path)
    config["model"]["tubelet_size"] = tubelet_size
    model = train_ac.build(config, CPU)[0]
    frames = toy_world.render(torch.full((2, 3, 2), 0.5), toy_world.random_background(torch.Generator().manual_seed(0)))

    latents = model.encode(frames)

    assert latents.shape[:2] == (2, 3) and latents.ndim == 4


def test_the_block_causal_predictor_refuses_frames_of_another_grid() -> None:
    predictor = BlockCausalPredictor(2, 12, 18, depth=1, num_heads=3, action_dimension=2, state_dimension=2)
    conditioning = torch.zeros(1, 3, 4)

    assert predictor(torch.zeros(1, 3, 4, 12), conditioning=conditioning).shape == (1, 3, 4, 12)
    with pytest.raises(ValueError, match="9 tokens"):
        predictor(torch.zeros(1, 3, 9, 12), conditioning=conditioning)
