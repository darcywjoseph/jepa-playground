"""The Cube environment: its steps and frames against a published episode, its state, success and expert."""

from typing import Any

import numpy as np
import pytest

from jepa_playground import envs, policies

# the first published episode: the state it starts in, its first four actions and the state they lead to.
START = [-1.89156, -1.77376, 1.89774, -1.69478, -1.5708, 2.30021, 0, 0, 0, 0, 0, 0, -0.00005, -0.00011, 2.74999]
START += [-0.86753, -0.49739, 0, 0, -1.21846, 0.54563, 0.2, -0.77936, 0, 0, 0.62658, 0.21479, -0.97666]
ACTIONS = [
    [0.05935, -0.06123, -0.14094, -0.0733, -0.01653],
    [-0.3026, 0.23533, -0.28293, -0.29751, 0.04131],
    [-0.63216, 0.35431, -0.32202, -0.25578, -0.09961],
    [-0.78466, 0.33744, -0.4755, -0.3395, -0.06436],
]
END = [-1.8735, -1.85267, 2.03337, -1.75471, -1.57077, 2.37401, 0.08746, -0.61633, 0.85765, -0.21587, 0.00037, 0.4474]
END += [-0.33043, 0.17912, 2.45639, -0.89355, -0.44896, 0.02808, 0, -1.21846, 0.54563, 0.19961, -0.77936, 0, 0]
END += [0.62658, 0.21479, -0.97666]


@pytest.fixture
def env() -> Any:
    return envs.make("cube", 1, seed=0).envs[0].unwrapped


def test_published_actions_lead_to_the_published_state(env: Any) -> None:
    env._set_state(START)
    for action in ACTIONS:
        info = env.step(np.array(action, dtype=np.float32))[4]

    np.testing.assert_allclose(info["observation"], END, atol=1e-3)
    np.testing.assert_array_equal(info["proprio"], info["observation"][:19])


def test_a_frame_has_the_colours_of_the_published_one(env: Any) -> None:
    env._set_state(START)
    frame = env.render().astype(int)

    for (row, column), colour in {(60, 101): (134, 61, 181), (200, 20): (32, 44, 56), (200, 200): (54, 64, 88)}.items():
        np.testing.assert_allclose(frame[row, column], colour, atol=12)
    # the line between two tiles of the floor.
    assert 1 <= (frame[200].min(axis=-1) > 120).sum() <= 3


def test_a_state_that_is_set_while_the_cube_is_held_leads_to_the_same_future(env: Any) -> None:
    acting = policies.expert.EXPERTS["cube"]
    while env.cube_position()[2] < 0.06:
        state = env.step(acting(env).astype(np.float32))[4]["observation"]
    actions = [acting(env)] * 5
    expected = [env.step(action)[4]["observation"] for action in actions]

    env.reset(seed=1)
    env._set_state(state)
    # neither the force on the finger nor the speed of the fingers and the cube is part of what is set.
    np.testing.assert_allclose(np.delete(env._info()["observation"], 18), np.delete(state, 18), atol=1e-2)
    for action, after in zip(actions, expected, strict=True):
        np.testing.assert_allclose(env.step(action)[4]["observation"][19:22], after[19:22], atol=0.05)  # 5 mm


@pytest.mark.parametrize(
    ("offset", "turn", "success"),
    [((0.03, 0.0), 0.0, True), ((0.0, -0.03), 1.0, True), ((0.05, 0.0), 0.0, False), ((0.03, 0.03), 0.0, False)],
)
def test_success_is_the_cube_within_four_centimetres_of_the_goal_at_any_angle(
    env: Any, offset: tuple[float, float], turn: float, success: bool
) -> None:
    goal = np.array(START)
    goal[19:21] += np.array(offset) * 10  # the state holds tenths of a metre
    goal[22:] = np.cos(turn / 2), 0, 0, np.sin(turn / 2), np.cos(turn), np.sin(turn)
    env._set_state(START)
    env._set_goal_state(goal)

    assert envs.find("cube").at_goal(env) is success
    assert env.step(np.zeros(5, dtype=np.float32))[2] is success


def test_the_goal_frame_shows_the_goal_state_and_other_frames_do_not_show_the_goal(env: Any) -> None:
    before = env.render()
    env._set_goal_state(START)
    goal_frame = env.goal_frame()

    assert np.array_equal(env.render(), before)
    env._set_state(START)
    assert np.array_equal(env.render(), goal_frame)
    assert not np.array_equal(goal_frame, before)


# measured over 1000 episodes. Cube: 1.00 with noise up to 0.2, 0.94 with 0.3. Scene: 1.00 without noise, 0.99 with
# 0.1 and 0.88 with 0.2. Nothing is drawn here, which would be slow.
@pytest.mark.parametrize("name", ["cube", "scene"])
@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_the_expert_brings_everything_to_its_goal(name: str, noise: float) -> None:
    episodes = 20
    batch = envs.make(name, episodes, seed=100)
    acting = policies.make("expert", name, noise)(batch, [np.random.default_rng(seed) for seed in range(episodes)])
    success = np.zeros(episodes, dtype=bool)
    for _ in range(envs.find(name).max_steps):
        for index, action in enumerate(next(acting)):
            if not success[index]:
                success[index] = batch.envs[index].step(action)[2]

    assert success.mean() >= 0.9


@pytest.mark.parametrize("name", ["cube", "scene"])
def test_no_episode_starts_at_its_goal(name: str) -> None:
    env: Any = envs.make(name, 1).envs[0].unwrapped

    # without drawing again, about 3 in 100 cube starts are at the goal.
    for seed in range(200):
        env.reset(seed=seed)
        assert not env._at_goal()
