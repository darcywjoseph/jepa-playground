"""Scripted policies that know the environment's state and its goal, one per environment."""

from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from jepa_playground.policies.common import Policy

if TYPE_CHECKING:
    from gymnasium.vector import SyncVectorEnv

# of the cube and scene experts, in metres.
CARRY_HEIGHT = 0.12  # of the cube's centre
TRAVEL_HEIGHT = 0.28  # of the gripper, over the handle of the window
NEAR = 0.02  # how far from a place still counts as there, half the cube's width
PRESS_DEPTH = 0.03  # how far below its top a button is pushed


def make(env_name: str) -> Policy:
    """Returns the expert of the named environment, or raises ValueError if it has none."""

    if env_name not in EXPERTS:
        raise ValueError(f"{env_name} has no expert policy; the environments that have one are {sorted(EXPERTS)}")
    action = EXPERTS[env_name]

    def play(env: "SyncVectorEnv", generators: Sequence[np.random.Generator]) -> Iterator[np.ndarray]:
        while True:
            yield np.stack([action(single.unwrapped) for single in env.envs]).astype(np.float32)

    return play


def _cube(env: Any, height: float = CARRY_HEIGHT) -> np.ndarray:
    """Grasps the cube from above, carries it over the goal at a height and lowers it there."""

    cube, goal = env.cube_position(), env.goal_position()
    gripper, closed = env.arm.position(env.data), env.arm.closed(env.data)
    over_cube, over_goal = (np.linalg.norm((point - cube)[:2]) < NEAR for point in (gripper, goal))
    at_cube = np.linalg.norm(cube - gripper) < NEAR
    # the fingers stop at 0.56 of their way when they hold the cube.
    held = at_cube and closed > 0.5

    if held and over_goal:
        target = goal
    elif held:
        # rises before it moves sideways, so the cube is not dragged over the table.
        target = np.array([*(goal if cube[2] > height / 2 else cube)[:2], height])
    else:
        target = cube if over_cube else np.array([*cube[:2], height])
    # the cube looks the same after a quarter turn, so the gripper never turns by more than an eighth.
    turn = (env.goal_yaw() if held else env.cube_yaw()) - env.arm.yaw(env.data)
    turn = (turn + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return _move(env, target, turn, close=bool(at_cube))


def _move(env: Any, target: np.ndarray, turn: float, close: bool) -> np.ndarray:
    """Returns the action that takes the gripper towards a target [3], turns it and closes or opens it."""

    move = np.array([*(target - env.arm.position(env.data)), turn, 1.0 if close else -1.0])
    return np.clip(move / env.arm.ACTION_SCALE, -1, 1)


def _pusht(env: Any) -> np.ndarray:
    # imported here because it needs a package of the envs extra.
    from jepa_playground.policies import pusht_expert

    return pusht_expert.act(env)


def _scene(env: Any) -> np.ndarray:
    """Sees to the drawer, then the window, then the cube. The first two are unlocked if need be and locked again."""

    gripper = env.arm.position(env.data)
    slide = np.abs(env.goal_slides() - env.slides()) > NEAR
    press = np.where(slide, ~env.unlocked(), env.unlocked() != env.goal_unlocked())
    index = next(iter(np.flatnonzero(slide | press)), None)
    if index is None:
        place = env.cube_position()
    else:
        place = env.button_position(index) if press[index] else env.handle_position(index)

    over = np.linalg.norm((place - gripper)[:2]) <= 2 * NEAR
    if not over and gripper[2] < TRAVEL_HEIGHT - NEAR:
        # rises before it moves sideways, so it does not take a handle with it.
        return _move(env, np.array([*gripper[:2], TRAVEL_HEIGHT]), 0.0, close=False)
    if index is None:
        return _cube(env, TRAVEL_HEIGHT)
    above = np.array([*place[:2], TRAVEL_HEIGHT])
    if press[index]:
        return _move(env, place - [0, 0, PRESS_DEPTH] if over else above, 0.0, close=True)
    held = bool(np.linalg.norm(place - gripper) < NEAR)
    target = env.handle_goal(index) if held else place if over else above
    # a handle looks the same after half a turn.
    turn = (env.HANDLE_YAWS[index] - env.arm.yaw(env.data) + np.pi / 2) % np.pi - np.pi / 2
    return _move(env, target, turn, close=held)


def _toy(env: Any) -> np.ndarray:
    """Moves straight at the goal."""

    return np.clip((env.goal_state - env.state).numpy(), env.action_space.low, env.action_space.high)


def _two_room(env: Any) -> np.ndarray:
    """Moves straight at the goal, or at the door while the goal is in the other room."""

    # imported here because it needs a package of the envs extra.
    from jepa_playground.envs import two_room

    position, goal = env.position, env.goal_state
    waypoint = goal
    if (position[0] < two_room.WALL_X) != (goal[0] < two_room.WALL_X):
        # a step beyond the middle of the wall: turning to the goal any earlier runs into the side of the door.
        beyond = two_room.SPEED if goal[0] > position[0] else -two_room.SPEED
        waypoint = np.array([two_room.WALL_X + beyond, two_room.DOOR_Y])
    move = waypoint - position
    return move / max(two_room.SPEED, np.linalg.norm(move))


EXPERTS: dict[str, Callable[[Any], np.ndarray]] = {
    "cube": _cube,
    "pusht": _pusht,
    "scene": _scene,
    "toy": _toy,
    "tworoom": _two_room,
}
