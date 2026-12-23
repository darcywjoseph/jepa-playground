"""The Scene environment: its steps and frames against published ones, its locks, state, success and expert."""

from typing import Any

import numpy as np
import pytest

from jepa_playground import envs, policies

# four published steps in which the gripper presses the drawer's button: the state before, the actions, the state after.
START = [-1.91099, -1.42461, 1.78876, -1.93613, -1.57073, -1.01678, 0.29876, 0.92728, -0.74154, -0.01473, 0.00146]
START += [0.03949, 1.17935, -0.50011, 1.88174, 0.77972, 0.62613, 2.87524, 0, -0.5, 0.55, 0.19961, 1, 0, 0, 0, 1, 0]
START += [0, 1, 0.05538, 0, 0, 1, 0.05538, 0, -0.04902, 0, 2.97046, 0]
ACTIONS = [
    [0.87565, -0.09204, -0.99212, 0.37236, 1],
    [0.29935, 0.10849, -1, -0.20443, -0.01783],
    [0.12109, -0.00313, -1, 0.10436, 1],
    [-0.05686, 0.0256, 0.98421, 0.65728, 1],
]
END = [-1.89424, -1.28407, 1.75956, -2.01564, -1.57078, -1.07122, 0.01181, -0.38345, -0.56378, 1.29768, -0.00032]
END += [-0.77549, 1.49337, -0.51193, 1.32456, 0.73306, 0.68016, 2.93124, 0.34456, -0.5, 0.55, 0.19961, 1, 0, 0, 0, 1, 0]
END += [1, 0, -2.27425, 0.15332, 0, 1, 0.05538, 0, -0.04902, 0, 2.97046, 0]
NAMES = envs.find("scene").state_names
STILL = np.zeros(5, dtype=np.float32)


@pytest.fixture
def env() -> Any:
    return envs.make("scene", 1, seed=0).envs[0].unwrapped


def changed(state: list[float], **entries: float) -> np.ndarray:
    """Returns state with other values for the entries of those names."""

    values = dict(zip(NAMES, state, strict=True))
    return np.array(list({**values, **entries}.values()))


def test_published_actions_lead_to_the_published_state(env: Any) -> None:
    env._set_state(START)
    for action in ACTIONS:
        info = env.step(np.array(action, dtype=np.float32))[4]

    np.testing.assert_allclose(info["observation"], END, atol=5e-3)
    np.testing.assert_array_equal(info["proprio"], info["observation"][:19])


def test_a_frame_has_the_colours_of_the_published_one(env: Any) -> None:
    for state, handle in ((START, (255, 255, 255)), (END, (255, 96, 121))):
        env._set_state(state)
        frame = env.render().astype(int)
        for (row, column), colour in {(103, 33): handle, (174, 131): (255, 254, 255), (210, 20): (29, 41, 57)}.items():
            np.testing.assert_allclose(frame[row, column], colour, atol=12)


def test_a_state_that_is_set_is_the_state(env: Any) -> None:
    env._set_state(END)

    # the force on the finger is not part of what is set.
    np.testing.assert_allclose(np.delete(env._info()["observation"], 18), np.delete(END, 18), atol=1e-3)


@pytest.mark.parametrize("part", ["drawer", "window"])
def test_only_what_is_unlocked_slides_and_copies_do_not_share_their_locks(part: str) -> None:
    copies: list[Any] = [single.unwrapped for single in envs.make("scene", 2, seed=0).envs]
    pushed = changed(START, drawer=-1.4, window=1.5, **{f"{part}_velocity": 1.0})
    for copy, locked in zip(copies, (True, False), strict=True):
        copy._set_state(changed(list(pushed), **{f"{part}_locked": locked, f"{part}_unlocked": not locked}))
    locked, unlocked = (
        dict(zip(NAMES, copy.step(STILL)[4]["observation"] - pushed, strict=True))[part] for copy in copies
    )

    assert abs(locked) < 0.02 and unlocked > 0.2


@pytest.mark.parametrize(
    ("goal", "success"),
    [
        ({}, True),
        # 3 cm and 5 cm; the state holds tenths of a metre for the cube, eighteenths and fifteenths for the others.
        ({"cube_x": -0.2, "drawer": -0.04902 - 0.03 * 18, "window": 2.97046 - 0.03 * 15}, True),
        ({"cube_x": 0.0}, False),
        ({"drawer": -0.04902 - 0.05 * 18}, False),
        ({"window": 2.97046 - 0.05 * 15}, False),
        ({"drawer_locked": 1, "drawer_unlocked": 0}, False),
        ({"window_locked": 1, "window_unlocked": 0}, False),
    ],
)
def test_success_is_the_cube_the_locks_the_drawer_and_the_window_at_the_goal(
    env: Any, goal: dict[str, float], success: bool
) -> None:
    env._set_state(START)
    env._set_goal_state(changed(START, **goal))

    assert envs.find("scene").at_goal(env) is success
    assert env.step(STILL)[2] is success


def test_no_episode_starts_at_its_goal(env: Any) -> None:
    for seed in range(200):
        env.reset(seed=seed)
        assert not env.step(STILL)[2]


def test_the_goal_frame_shows_the_goal_state_and_its_locks(env: Any) -> None:
    env._set_state(START)
    before = env.render()
    env._set_goal_state(END)
    goal_frame = env.goal_frame()

    assert np.array_equal(env.render(), before)
    env._set_state(END)
    assert np.array_equal(env.render(), goal_frame)
    assert not np.array_equal(goal_frame, before)


# measured over 1000 episodes: 1.00 without noise, 0.99 with 0.1 and 0.88 with 0.2. Nothing is drawn here.
@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_the_expert_brings_everything_to_its_goal(noise: float) -> None:
    episodes = 20
    batch = envs.make("scene", episodes, seed=100)
    acting = policies.make("expert", "scene", noise)(batch, [np.random.default_rng(seed) for seed in range(episodes)])
    success = np.zeros(episodes, dtype=bool)
    for _ in range(envs.find("scene").max_steps):
        for index, action in enumerate(next(acting)):
            if not success[index]:
                success[index] = batch.envs[index].step(action)[2]

    assert success.mean() >= 0.9
