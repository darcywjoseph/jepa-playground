import re
import subprocess
import sys
from typing import Any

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


@pytest.mark.parametrize("name", sorted(envs.ENVS))
def test_every_factor_is_a_state_entry_and_every_angle_a_factor(name: str) -> None:
    entry = envs.find(name)

    assert entry.factors
    assert set(entry.factors) <= set(entry.state_names)
    assert set(entry.angles) <= set(entry.factors)


def test_only_the_t_of_pusht_and_the_joints_of_reacher_are_angles() -> None:
    angles = {name: entry.angles for name, entry in envs.ENVS.items() if entry.angles}
    assert angles == {"pusht": ("block_angle",), "reacher": ("shoulder", "wrist")}


def judged(name: str, start: np.ndarray, goal: np.ndarray) -> tuple[bool, bool]:
    """Returns whether a start is at a goal by the registry, then by a step that asks for no movement."""

    env: Any = envs.make(name, 1, seed=0).envs[0].unwrapped
    env._set_state(start)
    env._set_goal_state(goal)
    return envs.find(name).at_goal(env), bool(env.step(np.zeros(env.action_space.shape, dtype=np.float32))[2])


@pytest.mark.parametrize("name", sorted(envs.ENVS))
def test_a_start_is_at_its_own_state_and_not_at_that_of_another_episode(name: str) -> None:
    states = []
    for seed, single in enumerate(envs.make(name, 2, seed=0).envs):
        observation, info = single.reset(seed=seed)  # two TwoRoom starts of one seed are the same.
        columns = {**info, **observation} if isinstance(observation, dict) else info
        states.append(np.array(columns[envs.find(name).state_column]))

    assert judged(name, states[0], states[0]) == (True, True)
    assert judged(name, states[0], states[1]) == (False, False)


@pytest.mark.parametrize(
    ("name", "start", "offset", "success"),
    [
        ("pusht", (100, 100, 300, 300, 0.1, 0, 0), (19, 0, 0, 0, 0, 0, 0), True),
        ("pusht", (100, 100, 300, 300, 0.1, 0, 0), (21, 0, 0, 0, 0, 0, 0), False),
        ("pusht", (100, 100, 300, 300, 0.1, 0, 0), (0, 0, 0, 0, 2 * np.pi - 0.3, 0, 0), True),
        ("pusht", (100, 100, 300, 300, 0.1, 0, 0), (0, 0, 0, 0, 0.4, 0, 0), False),
        ("pusht", (100, 100, 300, 300, 3.0, 0, 0), (0, 0, 0, 0, -8.0, 0, 0), False),
        ("pusht", (100, 100, 300, 300, 6.2, 0, 0), (0, 0, 0, 0, 0.1 - 4 * np.pi, 0, 0), True),
        ("toy", (0.5, 0.5), (0.09, 0), True),
        ("toy", (0.5, 0.5), (0.11, 0), False),
        ("tworoom", (50, 50), (15.9, 0), True),
        ("tworoom", (50, 50), (16.1, 0), False),
    ],
)
def test_the_registry_and_step_agree_on_how_near_the_goal_is_near_enough(
    name: str, start: tuple[float, ...], offset: tuple[float, ...], success: bool
) -> None:
    state = np.array(start, dtype=np.float32)
    assert judged(name, state, state + np.array(offset, dtype=np.float32)) == (success, success)


def test_a_push_moves_the_t_as_far_and_turns_it_as_much_as_in_stable_worldmodel() -> None:
    # the state its PushT (0.1.1) reaches from this start, which the published episodes were simulated with.
    env: Any = envs.make("pusht", 1, seed=0).envs[0].unwrapped
    env._set_state(np.array([150.0, 290.0, 256.0, 256.0, 0.5, 0.0, 0.0]))
    for _ in range(12):
        observation = env.step(np.array([0.4, 0.0], dtype=np.float32))[0]

    reached = [340.90593002, 290.0, 394.37795821, 294.47126572, 1.06770243, 148.68489075, 0.0]
    assert observation["state"] == pytest.approx(reached, abs=1e-6)


def test_a_pusht_frame_shows_the_agent_the_t_and_the_outline_where_the_state_has_them() -> None:
    env: Any = envs.make("pusht", 1, seed=0).envs[0].unwrapped
    env._set_state(np.array([100.0, 400.0, 380.0, 120.0, 0.0, 0.0, 0.0]))
    frame = env.render()

    # table positions, and the colours the published frames have there.
    expected = {
        (60, 60): (255, 255, 255),  # the table
        (100, 400): (78, 126, 255),  # the agent
        (380, 135): (143, 163, 184),  # the bar of the T
        (380, 200): (143, 163, 184),  # its stem
        (256, 300): (189, 245, 189),  # the green outline
    }
    for (x, y), colour in expected.items():
        assert tuple(frame[round(y * 224 / 512), round(x * 224 / 512)]) == colour


@pytest.mark.parametrize(
    ("start", "action", "positions"),
    [
        # stopped by the wall, from each room.
        ((90, 150), (1, 0), [(95, 150), (100, 150), (99.5, 150)]),
        ((130, 150), (-1, 0), [(125, 150), (124.5, 150)]),
        # held at the wall until it is level with the door, then through it.
        ((95, 70), (1, -0.2), [(100, 69), (99.5, 68), (99.5, 67), (99.5, 66), (99.5, 65), (104.5, 64)]),
        # stopped by the outer walls.
        ((30, 30), (-1, -1), [(25, 25), (21, 21), (21, 21)]),
        ((200, 200), (1, 1), [(203, 203)]),
    ],
)
def test_a_two_room_agent_stops_at_walls_and_passes_the_door_as_in_stable_worldmodel(
    start: tuple[float, float], action: tuple[float, float], positions: list[tuple[float, float]]
) -> None:
    # the positions its TwoRoom (0.1.1) reaches, which the published episodes were collected in.
    env: Any = envs.make("tworoom", 1, seed=0).envs[0].unwrapped
    env._set_state(start)

    reached = [env.step(np.array(action, dtype=np.float32))[0].tolist() for _ in positions]
    assert reached == [pytest.approx(position) for position in positions]


def test_a_two_room_frame_shows_the_agent_the_walls_and_the_door_in_the_published_colours() -> None:
    env: Any = envs.make("tworoom", 1, seed=0).envs[0].unwrapped
    env._set_state((60, 112))
    frame = env.render()

    expected = {
        (60, 112): (255, 0, 0),  # the agent
        (67, 112): (255, 100, 100),  # its radius away, where it has faded into the floor
        (160, 160): (255, 255, 255),  # the floor
        (112, 150): (0, 0, 0),  # the wall between the rooms
        (112, 49): (255, 255, 255),  # the door
        (12, 100): (0, 0, 0),  # the outer wall on the left
        (100, 211): (0, 0, 0),  # and at the bottom
        (5, 5): (255, 255, 255),  # outside the outer walls
    }
    for (x, y), colour in expected.items():
        assert tuple(frame[y, x]) == colour


@pytest.mark.parametrize("name", ["toy", "tworoom"])
def test_no_toy_or_two_room_episode_starts_at_its_goal(name: str) -> None:
    env: Any = envs.make(name, 1).envs[0].unwrapped
    # without drawing again, about 5 in 100 toy starts and 2 in 100 TwoRoom starts are at the goal.
    for seed in range(300):
        env.reset(seed=seed)
        assert not env._at_goal()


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
