from typing import cast

import numpy as np
import pytest

from jepa_playground import envs

NUM_ENVS = 4


@pytest.mark.parametrize("name", sorted(envs.ENVS))
def test_environments_step_with_random_actions_and_render_frames(name: str) -> None:
    env = envs.make(name, NUM_ENVS, seed=0)
    for _ in range(3):
        _, _, success, _, _ = env.step(env.action_space.sample())
    frames = np.stack(env.render())
    assert success.shape == (NUM_ENVS,) and success.dtype == bool
    assert frames.shape[0] == NUM_ENVS and frames.shape[-1] == 3 and frames.dtype == np.uint8
    assert not np.array_equal(frames[0], frames[1])


@pytest.mark.parametrize("name", sorted(envs.ENVS))
def test_the_same_seed_gives_the_same_episodes(name: str) -> None:
    def frames(seed: int) -> np.ndarray:
        env = envs.make(name, NUM_ENVS, seed=seed)
        env.step(env.action_space.sample())
        return np.stack(env.render())

    assert np.array_equal(frames(0), frames(0))
    assert not np.array_equal(frames(0), frames(1))


def test_an_unknown_name_is_refused() -> None:
    with pytest.raises(ValueError, match="pusht"):
        envs.make("pong", 1)


@pytest.mark.parametrize("name", ["pusht", "tworoom"])
def test_environments_match_stable_worldmodel(name: str) -> None:
    pytest.importorskip("stable_worldmodel")
    import gymnasium

    ours = envs.make(name, 1, seed=0).envs[0]
    theirs = gymnasium.make({"pusht": "swm/PushT-v1", "tworoom": "swm/TwoRoom-v1"}[name])
    ours.reset(seed=1)
    theirs.reset(seed=1)
    actions = np.random.default_rng(0).uniform(-1, 1, (20, 2)).astype(np.float32)
    for action in actions:
        _, _, ours_success, _, ours_info = ours.step(action)
        _, _, theirs_success, _, theirs_info = theirs.step(action)
        assert ours_success == theirs_success
    assert np.array_equal(cast(np.ndarray, ours.render()), cast(np.ndarray, theirs.render()))
    assert np.array_equal(ours_info["goal_state"], theirs_info["goal_state"])
