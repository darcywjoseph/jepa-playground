import sys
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


def test_a_missing_package_of_the_envs_extra_is_named_with_how_to_install_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "jepa_playground.envs.pusht", raising=False)
    monkeypatch.setitem(sys.modules, "pymunk", None)

    with pytest.raises(ImportError, match=r'pusht needs the envs extra: pip install "jepa-playground\[envs\]"'):
        envs.make("pusht", NUM_ENVS)


def test_an_import_error_of_an_environment_itself_is_not_taken_for_a_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(envs.ENVS, "broken", ("jepa_playground.envs.no_such_module", "Broken", "state"))

    with pytest.raises(ModuleNotFoundError, match="no_such_module") as error:
        envs.make("broken", NUM_ENVS)
    assert "extra" not in str(error.value)


def test_an_unknown_name_is_refused() -> None:
    with pytest.raises(ValueError, match="pusht"):
        envs.make("pong", 1)


@pytest.mark.parametrize("name", ["pusht", "tworoom"])
def test_environments_match_stable_worldmodel(name: str) -> None:
    pytest.importorskip(
        "stable_worldmodel",
        reason="needs stable-worldmodel 0.1.1 (github.com/galilai-group/stable-worldmodel), which no extra installs",
    )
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
