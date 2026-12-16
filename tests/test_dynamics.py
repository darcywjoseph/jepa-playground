"""Dynamics metrics on synthetic latents whose true value is known by construction."""

import math

import pytest
import torch

from jepa_playground.eval import dynamics


def episodes(count: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the episode [F] of each row of count episodes of length frames, and test [F], the second half."""

    episode = torch.arange(count).repeat_interleave(length)
    return episode, episode >= count // 2


def rollout(start: torch.Tensor, actions: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Returns the latents [E * T, D] of z' = a z + b u from start [E, D] under actions [E, T, A]."""

    path = [start]
    for step in range(actions.size(1) - 1):
        path.append(path[-1] @ a.T + actions[:, step] @ b.T)
    return torch.stack(path, dim=1).flatten(0, 1)


def test_distance_alignment_is_one_for_a_rotated_scaled_copy_of_the_state() -> None:
    generator = torch.Generator().manual_seed(0)
    episode, test = episodes(10, 30)
    state = torch.randn(300, 3, generator=generator).cumsum(dim=0)
    state = (state - state.mean(dim=0)) / state.std(dim=0)
    rotation = torch.linalg.qr(torch.randn(3, 3, generator=generator))[0]

    found = dynamics.distance_alignment(3 * state @ rotation, state, episode, test, offset=10)
    assert found == pytest.approx(1.0, abs=1e-9)


def test_distance_alignment_is_near_zero_for_a_latent_of_noise() -> None:
    generator = torch.Generator().manual_seed(0)
    episode, test = episodes(40, 50)
    state = torch.randn(2000, 2, generator=generator).cumsum(dim=0)
    latents = torch.randn(2000, 8, generator=generator)

    assert abs(dynamics.distance_alignment(latents, state, episode, test, offset=10)) < 0.1


def test_distance_alignment_gives_tied_distances_their_mean_rank() -> None:
    # score only the last goal: state distances 2, 1, 1 to it against latent distances 3, 2, 1.
    state, latents = torch.tensor([[2.0], [-1.0], [1.0], [0.0]]), torch.tensor([[3.0], [2.0], [1.0], [0.0]])
    found = dynamics.distance_alignment(
        latents, state, torch.zeros(4, dtype=torch.long), torch.ones(4, dtype=torch.bool), 3
    )
    assert found == pytest.approx(math.sqrt(3) / 2)


@pytest.mark.parametrize("stride", [1, 3])
def test_linear_dynamics_is_one_for_a_latent_that_follows_a_linear_map(stride: int) -> None:
    generator = torch.Generator().manual_seed(0)
    episode, test = episodes(20, 30)
    a = 0.9 * torch.linalg.qr(torch.randn(4, 4, generator=generator))[0]
    b = torch.randn(4, 2, generator=generator)
    actions = torch.randn(20, 30, 2, generator=generator)
    latents = rollout(torch.randn(20, 4, generator=generator), actions, a, b)

    found = dynamics.linear_dynamics(latents, actions.flatten(0, 1), episode, test, stride, ridge=1e-6)
    assert found == pytest.approx(1.0, abs=1e-3)


def test_linear_dynamics_is_zero_or_below_when_the_change_is_noise() -> None:
    generator = torch.Generator().manual_seed(0)
    episode, test = episodes(20, 30)
    latents = torch.randn(600, 4, generator=generator).cumsum(dim=0)
    actions = torch.randn(600, 2, generator=generator)

    assert dynamics.linear_dynamics(latents, actions, episode, test, stride=1, ridge=1.0) < 0.05


def test_linear_dynamics_is_about_zero_for_frames_in_random_order() -> None:
    generator = torch.Generator().manual_seed(0)
    episode, test = episodes(40, 30)
    latents, actions = torch.randn(1200, 4, generator=generator), torch.randn(1200, 2, generator=generator)

    assert abs(dynamics.linear_dynamics(latents, actions, episode, test, stride=1, ridge=1.0)) < 0.05


def test_inverse_dynamics_is_one_when_the_step_is_a_full_rank_map_of_the_action() -> None:
    generator = torch.Generator().manual_seed(0)
    episode, test = episodes(20, 30)
    actions = torch.randn(20, 30, 2, generator=generator)
    latents = rollout(
        torch.randn(20, 5, generator=generator), actions, torch.eye(5), torch.randn(5, 2, generator=generator)
    )

    found = dynamics.inverse_dynamics(latents, actions.flatten(0, 1), episode, test, stride=1, ridge=1e-6)
    assert found == pytest.approx(1.0, abs=1e-3)


def test_inverse_dynamics_is_zero_or_below_when_the_latent_ignores_the_action() -> None:
    generator = torch.Generator().manual_seed(0)
    episode, test = episodes(20, 30)
    latents = torch.randn(600, 5, generator=generator).cumsum(dim=0)
    actions = torch.randn(600, 2, generator=generator)

    assert dynamics.inverse_dynamics(latents, actions, episode, test, stride=1, ridge=1.0) < 0.05


def test_an_action_row_of_nan_drops_its_pairs_and_leaves_the_rest() -> None:
    generator = torch.Generator().manual_seed(0)
    episode, test = episodes(20, 30)
    a, b = 0.9 * torch.eye(4), torch.randn(4, 2, generator=generator)
    actions = torch.randn(20, 30, 2, generator=generator)
    latents = rollout(torch.randn(20, 4, generator=generator), actions, a, b)
    actions = actions.flatten(0, 1)
    actions[[29, 45, 315, 599]] = torch.nan  # hit train and test episodes, mid-episode and last

    assert dynamics.linear_dynamics(latents, actions, episode, test, 2, ridge=1e-6) == pytest.approx(1.0, abs=1e-3)
    assert dynamics.inverse_dynamics(latents, actions, episode, test, 1, ridge=1e-6) == pytest.approx(1.0, abs=1e-3)


def test_straightness_is_one_on_a_line_and_the_turn_on_a_circle() -> None:
    episode, test = episodes(2, 20)
    steps = torch.arange(20.0).repeat(2)
    line = steps[:, None] * torch.tensor([1.0, 2.0, -1.0])
    theta = 0.3
    circle = torch.stack([torch.cos(theta * steps), torch.sin(theta * steps)], dim=1)

    assert dynamics.straightness(line, episode, test, stride=1) == pytest.approx(1.0)
    assert dynamics.straightness(circle, episode, test, stride=1) == pytest.approx(math.cos(theta))
    assert dynamics.straightness(circle, episode, test, stride=2) == pytest.approx(math.cos(2 * theta))


def test_independent_frames_have_straightness_minus_a_half_and_smoothness_zero() -> None:
    episode, test = episodes(20, 100)
    latents = torch.randn(2000, 64, generator=torch.Generator().manual_seed(0))

    assert dynamics.straightness(latents, episode, test, stride=1) == pytest.approx(-0.5, abs=0.05)
    assert dynamics.smoothness(latents, episode, test, stride=1) == pytest.approx(0.0, abs=0.05)


def test_a_slow_path_has_smoothness_near_one() -> None:
    episode, test = episodes(10, 50)
    starts = torch.randn(10, 3, generator=torch.Generator().manual_seed(0)).repeat_interleave(50, dim=0)
    latents = starts + 0.01 * torch.arange(50.0).repeat(10)[:, None]

    assert dynamics.smoothness(latents, episode, test, stride=1) > 0.99


def test_no_pair_spans_two_episodes() -> None:
    # place the second straight episode far from the first, heading another way.
    episode = torch.arange(2).repeat_interleave(10)
    steps = torch.arange(10.0)[:, None]
    latents = torch.cat([steps * torch.tensor([1.0, 0.0]), 100 + steps * torch.tensor([0.0, 1.0])])
    test = torch.ones(20, dtype=torch.bool)

    assert dynamics.straightness(latents, episode, test, stride=1) == pytest.approx(1.0)
    assert dynamics.straightness(latents, episode, test, stride=3) == pytest.approx(1.0)
    assert dynamics.smoothness(latents, episode, test, stride=1) > 0.99


def test_a_stride_longer_than_every_episode_gives_nan() -> None:
    generator = torch.Generator().manual_seed(0)
    episode, test = episodes(6, 4)
    latents, actions = torch.randn(24, 3, generator=generator), torch.randn(24, 2, generator=generator)

    assert math.isnan(dynamics.linear_dynamics(latents, actions, episode, test, stride=5, ridge=1.0))
    assert math.isnan(dynamics.inverse_dynamics(latents, actions, episode, test, stride=5, ridge=1.0))
    assert math.isnan(dynamics.straightness(latents, episode, test, stride=5))
    assert math.isnan(dynamics.smoothness(latents, episode, test, stride=5))
    assert math.isnan(dynamics.distance_alignment(latents, latents, episodes(12, 2)[0], test, offset=5))


def test_a_stride_below_one_is_refused() -> None:
    episode, test = episodes(2, 4)
    with pytest.raises(ValueError):
        dynamics.straightness(torch.randn(8, 2), episode, test, stride=0)
