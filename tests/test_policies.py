"""Policies: how often the experts reach their goals, and what noise does to an action."""

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from jepa_playground import envs, policies
from jepa_playground.collect import play_episodes
from jepa_playground.policies.expert import EXPERTS

NUM_ENVS = 4


def success_rate(env_name: str, policy: str, noise: float = 0.0, episodes: int = 40) -> float:
    acting = policies.make(policy, env_name, noise)
    played = play_episodes(env_name, acting, range(1000, 1000 + episodes), envs.find(env_name).max_steps)
    return sum(success for _, success in played) / episodes


def first_actions(env: Any, policy: policies.Policy) -> np.ndarray:
    return next(policy(env, [np.random.default_rng(seed) for seed in range(env.num_envs)]))


# measured over 1000 episodes: toy 1.00, tworoom 1.00. pusht reaches 299 of 300, and 143 of 200 with noise 0.2.
# Random actions reach 0.05 in tworoom, over 1000.
@pytest.mark.parametrize(("env_name", "floor"), [("toy", 1.0), ("tworoom", 1.0), ("pusht", 0.95)])
def test_an_expert_reaches_its_goal_in_nearly_every_episode(env_name: str, floor: float) -> None:
    assert success_rate(env_name, "expert") >= floor


def test_the_two_room_expert_still_reaches_its_goal_with_noise_and_random_actions_rarely_do() -> None:
    assert success_rate("tworoom", "expert", noise=0.25) >= 0.9
    assert success_rate("tworoom", "random") <= 0.3


@pytest.mark.parametrize(
    ("name", "env_name"), [*(("expert", name) for name in EXPERTS), *(("random", name) for name in sorted(envs.ENVS))]
)
def test_noise_changes_an_action_but_keeps_it_inside_the_action_space(name: str, env_name: str) -> None:
    env = envs.make(env_name, NUM_ENVS, seed=0)
    plain = first_actions(env, policies.make(name, env_name))
    silent = first_actions(env, policies.make(name, env_name, noise=0))
    noisy = first_actions(env, policies.make(name, env_name, noise=2))

    assert np.array_equal(silent, plain)
    assert not np.array_equal(noisy, plain)
    for actions in (plain, noisy):
        assert actions.dtype == np.float32
        assert env.action_space.contains(actions)


def test_noise_is_a_share_of_the_action_range() -> None:
    env = envs.make("toy", 2000, seed=0)

    def still(env: object, generators: object) -> Iterator[np.ndarray]:
        while True:
            yield np.zeros((2000, 2), dtype=np.float32)

    actions = first_actions(env, policies.add_noise(still, 0.1))

    # the toy world's actions go from -0.1 to 0.1.
    assert actions.std() == pytest.approx(0.02, rel=0.05)


def test_a_policy_that_cannot_be_made_is_refused_with_the_choices() -> None:
    with pytest.raises(ValueError, match=r"unknown policy 'clever'; choose from \['expert', 'planner', 'random'\]"):
        policies.make("clever", "toy")
    choices = r"\['cube', 'pusht', 'scene', 'toy', 'tworoom'\]"
    with pytest.raises(ValueError, match=rf"pong has no expert policy; .* {choices}"):
        policies.make("expert", "pong")
    for noise in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="noise must be"):
            policies.make("random", "toy", noise)


def test_a_collected_pusht_episode_ends_with_the_block_on_the_goal_its_frames_show() -> None:
    from jepa_playground.envs import pusht

    (episode, success), *_ = play_episodes("pusht", policies.make("expert", "pusht"), [0], envs.find("pusht").max_steps)
    single: Any = envs.make("pusht", 1).envs[0].unwrapped
    single._set_state(episode["state"][-1].numpy())

    assert success
    assert np.linalg.norm(np.asarray(single.block.position) - pusht.OUTLINE_POSE[:2]) < 20


def test_a_recorded_pusht_state_that_is_set_gives_back_that_state_and_its_frame() -> None:
    [(episode, _)] = play_episodes("pusht", policies.make("expert", "pusht"), [0], envs.find("pusht").max_steps)
    single: Any = envs.make("pusht", 1).envs[0].unwrapped

    for state, frame in zip(episode["state"].numpy(), episode["pixels"].numpy(), strict=True):
        single._set_state(state)
        assert single._observation()["state"] == pytest.approx(state, abs=1e-9)
        # the recorded state is rounded to float32, which can move the edge of a shape by a pixel.
        assert (np.abs(single.render().astype(int) - frame) > 8).mean() < 0.0005
