"""A two-link arm to bring to a goal pose: dm_control's reacher, seen as in the published LeWM episodes."""

import functools
from typing import Any

import gymnasium
import mujoco
import numpy as np
from dm_control.suite import reacher
from gymnasium import spaces

from jepa_playground.envs.canvas import canvas_of, texels

PHYSICS_STEPS = 2  # of 0.02 s, per environment step
POSE_LIMITS = np.array([np.pi, np.radians(160)])  # starts and goals are drawn within these; only the wrist has a stop
TARGET_DISTANCES = 0.05, 0.2  # from the shoulder
SUCCESS_ANGLE = 0.05  # how close each joint must get to the goal pose, in radians


@functools.cache
def _model() -> Any:
    """Returns the MuJoCo model, which nothing changes after this and every copy shares."""

    model = mujoco.MjModel.from_xml_string(*reacher.get_model_and_assets())
    model.mat_rgba[model.material("target").id, 3] = 0  # the published frames do not show the target
    # MuJoCo 3.12 moved the floor's tiles from its centre to its corner; this moves them back to the published frames'.
    grid = texels(model, "grid")
    width = grid.shape[1]
    corner = int(model.geom("ground").size[0] / 2 * width)  # a texture is 2 m wide
    grid[:] = np.roll(grid, corner - width // 2, axis=(0, 1))
    return model


def draw(pose: np.ndarray) -> np.ndarray:
    """Returns the frame of the arm in a pose, [2] joint angles, as uint8 [SIZE, SIZE, 3]."""

    canvas = canvas_of(_model())
    canvas.data.qpos[:] = pose
    mujoco.mj_fwdPosition(_model(), canvas.data)
    return canvas.draw(canvas.data, "fixed")


class ReacherEnv(gymnasium.Env):
    """An arm whose shoulder and wrist are turned by motors until both joints are at the angles of a goal pose.

    The state is the published "observation" column: the joint angles, the vector from the fingertip to the target and
    the joint velocities, [6]. The target is dm_control's own goal. As in the published episodes it is not drawn and
    has no part in success.
    """

    metadata = {"render_modes": ["rgb_array"]}
    render_mode = "rgb_array"

    def __init__(self) -> None:
        self.observation_space = spaces.Box(-np.inf, np.inf, (6,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.data: Any = mujoco.MjData(_model())

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Draws a start pose, a goal pose and a target from seed. The arm starts at rest."""

        super().reset(seed=seed)
        start, goal = self.np_random.uniform(-POSE_LIMITS, POSE_LIMITS, (2, 2))
        # the same pose by the shorter way round: the shoulder has no stop, and a pose a turn away is no success.
        goal[0] = start[0] + (goal[0] - start[0] + np.pi) % (2 * np.pi) - np.pi
        angle, distance = self.np_random.uniform(0, 2 * np.pi), self.np_random.uniform(*TARGET_DISTANCES)
        self._place(start, np.zeros(2))
        self.target = distance * np.array([np.sin(angle), np.cos(angle)])
        self._set_goal_state(np.concatenate([goal, np.zeros(4)]))
        info = self._info()
        return info["observation"], info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Applies the motors' torques for PHYSICS_STEPS, or until the arm is at the goal pose."""

        self.data.ctrl[:] = action
        for _ in range(PHYSICS_STEPS):
            mujoco.mj_step(_model(), self.data)
            success = self._at_goal()
            if success:
                break
        mujoco.mj_kinematics(_model(), self.data)
        info = self._info()
        return info["observation"], 0.0, success, False, info

    def render(self) -> np.ndarray:
        """Returns the frame, uint8 [SIZE, SIZE, 3]."""

        return draw(self.data.qpos)

    def goal_frame(self) -> np.ndarray:
        """Returns the frame with the arm in the goal pose, uint8 [SIZE, SIZE, 3]."""

        return draw(self.goal_state[:2])

    def proprio(self) -> np.ndarray:
        """Returns the joint angles and velocities, float32 [4]."""

        return np.concatenate([self.data.qpos, self.data.qvel], dtype=np.float32)

    def _at_goal(self) -> bool:
        return bool((np.abs(self.data.qpos - self.goal_state[:2]) < SUCCESS_ANGLE).all())

    def _info(self) -> dict[str, Any]:
        to_target = self.target - self._fingertip()
        state = np.concatenate([self.data.qpos, to_target, self.data.qvel], dtype=np.float32)
        return {"observation": state, "proprio": self.proprio()}

    def _fingertip(self) -> np.ndarray:
        position: np.ndarray = self.data.geom("finger").xpos[:2]
        return position

    def _place(self, pose: np.ndarray, velocity: np.ndarray) -> None:
        mujoco.mj_resetData(_model(), self.data)
        self.data.qpos[:], self.data.qvel[:] = pose, velocity
        mujoco.mj_kinematics(_model(), self.data)

    def _set_state(self, state: Any) -> None:
        pose, to_target, velocity = np.split(np.asarray(state, dtype=np.float64), 3)
        self._place(pose, velocity)
        self.target = self._fingertip() + to_target

    def _set_goal_state(self, goal_state: Any) -> None:
        self.goal_state = np.asarray(goal_state, dtype=np.float64)
