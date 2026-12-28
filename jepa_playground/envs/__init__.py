"""Batched environments, made by name."""

import importlib
import math
import operator
import os
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from gymnasium.vector import SyncVectorEnv

# MuJoCo draws through a window unless this is set before its import, and a machine without a display has none.
if sys.platform == "linux" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    os.environ.setdefault("MUJOCO_GL", "egl")


class Env(NamedTuple):
    """An environment's module, class, state column, state entry names and step limit of a collected episode.

    goal_state is the goal a collected episode plays to, for an environment that would otherwise draw one it does
    not show. at_goal tells whether an unwrapped environment is at its goal now, as `step` would judge its state.
    factors names the state entries that are factors of variation, each of which a single frame shows, and angles
    those of them that are angles in radians, whose sine and cosine hold all that a frame shows of them.
    """

    module: str
    cls: str
    state_column: str
    state_names: tuple[str, ...] = ()
    max_steps: int = 100
    goal_state: tuple[float, ...] | None = None
    at_goal: Callable[[Any], bool] = operator.methodcaller("_at_goal")
    factors: tuple[str, ...] = ()
    angles: tuple[str, ...] = ()


ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
CUBE_STATE = (
    *ARM_JOINTS,
    *(f"{joint}_velocity" for joint in ARM_JOINTS),
    *("gripper_x", "gripper_y", "gripper_z", "gripper_yaw_cos", "gripper_yaw_sin"),
    *("gripper_closed", "gripper_press"),
    *("cube_x", "cube_y", "cube_z", "cube_quaternion_w", "cube_quaternion_x", "cube_quaternion_y"),
    *("cube_quaternion_z", "cube_yaw_cos", "cube_yaw_sin"),
)
CUBE_FACTORS = ("gripper_x", "gripper_y", "gripper_z", "gripper_closed", "cube_x", "cube_y", "cube_z")
ENVS = {
    "cube": Env(
        "jepa_playground.envs.cube",
        "CubeEnv",
        "observation",
        CUBE_STATE,
        200,
        factors=CUBE_FACTORS,
    ),
    "pusht": Env(
        "jepa_playground.envs.pusht",
        "PushT",
        "state",
        ("agent_x", "agent_y", "block_x", "block_y", "block_angle", "agent_vx", "agent_vy"),
        200,
        # the T on the green outline the frames show, and the agent below it.
        (256.0, 400.0, 256.0, 256.0, math.pi / 4, 0.0, 0.0),
        factors=("agent_x", "agent_y", "block_x", "block_y", "block_angle"),
        angles=("block_angle",),
    ),
    "reacher": Env(
        "jepa_playground.envs.reacher",
        "ReacherEnv",
        "observation",
        ("shoulder", "wrist", "to_target_x", "to_target_y", "shoulder_velocity", "wrist_velocity"),
        200,
        factors=("shoulder", "wrist"),
        angles=("shoulder", "wrist"),
    ),
    "scene": Env(
        "jepa_playground.envs.scene",
        "SceneEnv",
        "observation",
        (
            *CUBE_STATE,
            *("drawer_locked", "drawer_unlocked", "drawer_button", "drawer_button_velocity"),
            *("window_locked", "window_unlocked", "window_button", "window_button_velocity"),
            *("drawer", "drawer_velocity", "window", "window_velocity"),
        ),
        300,
        factors=(*CUBE_FACTORS, "drawer", "window"),
    ),
    "toy": Env("jepa_playground.envs.toy", "ToyEnv", "state", ("x", "y"), factors=("x", "y")),
    "tworoom": Env(
        "jepa_playground.envs.two_room",
        "TwoRoom",
        "proprio",
        ("agent_x", "agent_y"),
        factors=("agent_x", "agent_y"),
    ),
}
# the extra that installs each package an environment may lack.
EXTRAS = {
    **dict.fromkeys(("cv2", "gymnasium", "pygame", "pymunk", "shapely"), "envs"),
    **dict.fromkeys(("dm_control", "mujoco", "ogbench"), "mujoco"),
}


def find(name: str) -> Env:
    """Returns the entry of ENVS with that name, or raises ValueError if there is none."""

    if name not in ENVS:
        raise ValueError(f"unknown environment {name!r}; choose from {sorted(ENVS)}")
    return ENVS[name]


def make(name: str, num_envs: int, seed: int | None = None) -> "SyncVectorEnv":
    """Returns num_envs copies of an environment behind Gymnasium's vector API, seeded and reset.

    `step` returns success as `terminated`, and a finished environment stays as it is until `reset`.
    A later `reset` is repeatable only when it is given a seed.
    `render` returns one frame [H, W, 3] per environment.
    """

    entry = find(name)
    try:
        from gymnasium.vector import AutoresetMode, SyncVectorEnv

        env_cls = getattr(importlib.import_module(entry.module), entry.cls)
    except ImportError as error:
        if error.name not in EXTRAS:
            raise
        extra = EXTRAS[error.name]
        raise ImportError(f'{name} needs the {extra} extra: pip install "jepa-playground[{extra}]"') from error
    env = SyncVectorEnv([env_cls] * num_envs, autoreset_mode=AutoresetMode.DISABLED)
    env.action_space.seed(seed)
    env.reset(seed=seed)
    return env
