"""The Reacher environment: its state, when it succeeds, and that its frames look like the published ones."""

import threading
from typing import Any

import numpy as np
import pytest

from jepa_playground import envs

STATE = np.array([1.2, -2.0, 0.05, -0.1, 0.7, -1.5], dtype=np.float32)


@pytest.fixture
def env() -> Any:
    return envs.make("reacher", 1, seed=0).envs[0].unwrapped


def test_a_state_that_is_set_is_the_state_reported_and_leads_to_the_same_future(env: Any) -> None:
    actions = np.random.default_rng(0).uniform(-1, 1, (20, 2)).astype(np.float32)
    states = [env.step(action)[4]["observation"] for action in actions]

    env.reset(seed=1)
    env._set_state(states[9])
    np.testing.assert_allclose(env._info()["observation"], states[9], atol=1e-6)
    for action, state in zip(actions[10:], states[10:], strict=True):
        np.testing.assert_allclose(env.step(action)[4]["observation"], state, atol=1e-4)


@pytest.mark.parametrize(
    ("offset", "success"), [((0.03, -0.03), True), ((0.08, 0.0), False), ((0.0, 0.08), False), ((2 * np.pi, 0), False)]
)
def test_success_is_both_joints_near_the_angles_of_the_goal(
    env: Any, offset: tuple[float, float], success: bool
) -> None:
    goal = np.array([0.5, 1.0, 0, 0, 0, 0])
    env._set_goal_state(goal)
    env._set_state(goal + [*offset, 0, 0, 0, 0])

    assert envs.find("reacher").at_goal(env) is success
    assert env.step(np.zeros(2, dtype=np.float32))[2] is success


def test_the_goal_is_never_more_than_half_a_turn_of_the_shoulder_from_the_start(env: Any) -> None:
    for seed in range(200):
        env.reset(seed=seed)
        assert abs(env.goal_state[0] - env.data.qpos[0]) <= np.pi


def test_a_frame_shows_the_arm_but_not_the_target_or_the_speed(env: Any) -> None:
    def frame(*state: float) -> np.ndarray:
        env._set_state(state)
        return env.render()

    assert np.array_equal(frame(*STATE), frame(*STATE[:2], 0.1, 0.1, 0, 0))
    assert not np.array_equal(frame(*STATE), frame(STATE[0] + 0.1, *STATE[1:]))


@pytest.mark.parametrize("joint", ["shoulder", "wrist"])
def test_a_full_turn_of_a_joint_changes_neither_its_sine_and_cosine_nor_the_frame(env: Any, joint: str) -> None:
    entry = envs.find("reacher")
    index = entry.state_names.index(joint)
    angles, frames = [], []
    for turn in (0, 2 * np.pi):
        state = STATE.astype(np.float64)
        state[index] += turn
        env._set_state(state)
        angles.append(env._info()["observation"][index])
        frames.append(env.render())

    assert joint in entry.angles
    assert angles[1] - angles[0] == pytest.approx(2 * np.pi)
    np.testing.assert_allclose(np.sin(angles[1]), np.sin(angles[0]), atol=1e-6)
    np.testing.assert_allclose(np.cos(angles[1]), np.cos(angles[0]), atol=1e-6)
    assert np.array_equal(*frames)


def test_another_thread_draws_the_same_frame(env: Any) -> None:
    # each thread has a canvas of its own, so a user's thread draws what the main one does.
    frames = [env.render()]
    thread = threading.Thread(target=lambda: frames.append(env.render()), daemon=True)
    thread.start()
    thread.join(timeout=60)

    assert len(frames) == 2, "drawing in another thread failed or never ended"
    assert np.array_equal(*frames)


def test_the_tiles_of_the_floor_meet_in_the_middle_as_in_the_published_frames(env: Any) -> None:
    env._set_state(np.zeros(6))
    frame = env.render().mean(axis=-1)
    dark, light = (frame[30, 60], frame[190, 160]), (frame[30, 160], frame[190, 60])

    assert max(dark) + 20 < min(light)
