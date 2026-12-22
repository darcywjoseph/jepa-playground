import re
import subprocess
import sys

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


@pytest.mark.parametrize(
    ("name", "package", "extra"),
    [("pusht", "pymunk", "envs"), ("reacher", "mujoco", "mujoco"), ("cube", "ogbench", "mujoco")],
)
def test_a_missing_package_is_answered_with_the_extra_that_installs_it(
    name: str, package: str, extra: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(sys.modules, envs.ENVS[name].module, raising=False)
    monkeypatch.setitem(sys.modules, package, None)

    message = f'{name} needs the {extra} extra: pip install "jepa-playground[{extra}]"'
    with pytest.raises(ImportError, match=f"^{re.escape(message)}$"):
        envs.make(name, NUM_ENVS)


def test_the_registry_loads_no_engine_until_an_environment_is_made() -> None:
    engines = {"dm_control", "gymnasium", "mujoco", "ogbench", "pymunk"}
    code = f"import sys, jepa_playground.envs; print({engines} & set(sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout == "set()\n"


def test_an_import_error_of_an_environment_itself_is_not_taken_for_a_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(envs.ENVS, "broken", envs.Env("jepa_playground.envs.no_such_module", "Broken", "state"))

    with pytest.raises(ModuleNotFoundError, match="no_such_module") as error:
        envs.make("broken", NUM_ENVS)
    assert "extra" not in str(error.value)


def test_an_unknown_name_is_refused() -> None:
    with pytest.raises(ValueError, match="pusht"):
        envs.make("pong", 1)
