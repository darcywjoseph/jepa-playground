"""Policies: how often the experts reach their goals, and what noise does to an action."""

import numpy as np
import pytest

from jepa_playground import envs, policies
from jepa_playground.data.collect import play_episodes

NUM_ENVS = 4


def success_rate(env_name: str, policy: str, noise: float = 0.0, episodes: int = 40) -> float:
    acting = policies.make(policy, env_name, noise)
    played = play_episodes(env_name, acting, range(1000, 1000 + episodes), envs.find(env_name).max_steps)
    return sum(success for _, success in played) / episodes


def generators() -> list[np.random.Generator]:
    return [np.random.default_rng(seed) for seed in range(NUM_ENVS)]


# measured over 1000 episodes: toy 1.00, tworoom 1.00, pusht 0.96. Random actions reach 0.07 in tworoom, over 200.
@pytest.mark.parametrize(("env_name", "floor"), [("toy", 1.0), ("tworoom", 1.0), ("pusht", 0.85)])
def test_an_expert_reaches_its_goal_in_nearly_every_episode(env_name: str, floor: float) -> None:
    assert success_rate(env_name, "expert") >= floor


def test_the_two_room_expert_still_reaches_its_goal_with_noise_and_random_actions_rarely_do() -> None:
    assert success_rate("tworoom", "expert", noise=0.25) >= 0.9
    assert success_rate("tworoom", "random") <= 0.3


@pytest.mark.parametrize("env_name", sorted(envs.ENVS))
@pytest.mark.parametrize("name", sorted(policies.POLICIES))
def test_noise_changes_an_action_but_keeps_it_inside_the_action_space(name: str, env_name: str) -> None:
    env = envs.make(env_name, NUM_ENVS, seed=0)
    plain = policies.make(name, env_name)(env, generators())
    silent = policies.make(name, env_name, noise=0)(env, generators())
    noisy = policies.make(name, env_name, noise=2)(env, generators())

    assert np.array_equal(silent, plain)
    assert not np.array_equal(noisy, plain)
    for actions in (plain, noisy):
        assert actions.dtype == np.float32
        assert env.action_space.contains(actions)


def test_noise_is_a_share_of_the_action_range() -> None:
    env = envs.make("toy", 2000, seed=0)
    streams = [np.random.default_rng(seed) for seed in range(2000)]

    def still(env: object, generators: object) -> np.ndarray:
        return np.zeros((2000, 2), dtype=np.float32)

    actions = policies.add_noise(still, 0.1)(env, streams)

    # the toy world's actions go from -0.1 to 0.1.
    assert actions.std() == pytest.approx(0.02, rel=0.05)


def test_a_policy_that_cannot_be_made_is_refused_with_the_choices() -> None:
    with pytest.raises(ValueError, match=r"unknown policy 'clever'; choose from \['expert', 'random'\]"):
        policies.make("clever", "toy")
    with pytest.raises(ValueError, match=r"pong has no expert policy; .* \['pusht', 'toy', 'tworoom'\]"):
        policies.make("expert", "pong")
    for noise in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="noise must be"):
            policies.make("random", "toy", noise)
