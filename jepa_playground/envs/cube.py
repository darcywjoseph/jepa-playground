"""A robot arm that moves a cube to a goal: OGBench's single cube, seen as in the published LeWM episodes."""

import functools
import pathlib
from typing import Any

import gymnasium
import mujoco
import numpy as np
import ogbench
from gymnasium import spaces
from ogbench.manipspace.controllers import DiffIKController
from ogbench.manipspace.envs import cube_env

from jepa_playground.envs.canvas import SIZE, canvas_of, texels

PHYSICS_STEPS = 25  # of 0.002 s, per environment step
SUCCESS_DISTANCE = 0.04  # how close the cube's centre must get to the goal's, in metres
START = np.array([0.425, 0.0, 0.275])  # where the gripper starts, between its fingertips
CUBE = slice(14, 21)  # the cube's position and quaternion in qpos

# the state holds (position - ORIGIN) * POSITION_SCALE, and how far the gripper is closed times CLOSED_SCALE.
ORIGIN, POSITION_SCALE, CLOSED_SCALE = np.array([0.425, 0.0, 0.0]), 10.0, 3.0


class Arm:
    """The UR5e arm and Robotiq gripper of OGBench's scenes: reads and sets its pose, and turns actions into controls.

    Its pose is described as in the first 19 entries of OGBench's observations: the joint angles [6] and velocities [6],
    the gripper's scaled position [3], the cosine and sine of its yaw, how far it is closed, scaled, and how hard its
    right finger presses on something, 0 to 1.
    """

    POSE_SIZE = 19
    JOINTS, GRIPPER = slice(6), slice(6, 14)  # in qpos; the joints have the same places in qvel and ctrl
    CLOSED = 0.8  # the angle of the gripper's driving joint when it is closed
    LINKAGE = np.array([1, 0, 1, -1, 1, 0, 1, -1])  # the angles of the gripper's joints, as multiples of that one
    FULL_PRESS = 50.0  # newtons
    HOME = np.array([-0.5, -0.5, 0.5, -0.5, -0.5, 0.0]) * np.pi  # where the search for the angles of a pose starts
    WORKSPACE = np.array([[0.25, -0.35, 0.02], [0.6, 0.35, 0.35]])  # the gripper is kept inside
    # what an action of 1 asks for: metres along x, y and z, radians about z, and a share of the way to closed.
    ACTION_SCALE = np.array([0.05, 0.05, 0.05, 0.3, 1.0])

    def __init__(self, model: Any) -> None:
        self._grip = model.site("ur5e/robotiq/pinch").id
        self._finger = model.body("ur5e/robotiq/right_pad").id
        self._ik = DiffIKController(_arm_model(), ["attachment_site"])
        self._flange = _flange(model)

    def position(self, data: Any) -> np.ndarray:
        """Returns the point between the fingertips, [3] metres."""

        position: np.ndarray = data.site_xpos[self._grip]
        return position

    def yaw(self, data: Any) -> float:
        """Returns the gripper's angle about the vertical, which it always points down along."""

        rotation = data.site_xmat[self._grip]
        return float(np.arctan2(rotation[3], rotation[0]))

    def closed(self, data: Any) -> float:
        """Returns how far the gripper is closed, 0 to 1."""

        return float(np.clip(data.qpos[self.GRIPPER.start] / self.CLOSED, 0, 1))

    def read(self, data: Any) -> np.ndarray:
        """Returns the arm's pose, [POSE_SIZE]."""

        press = np.clip(np.linalg.norm(data.cfrc_ext[self._finger]) / self.FULL_PRESS, 0, 1)
        position, yaw = (self.position(data) - ORIGIN) * POSITION_SCALE, self.yaw(data)
        closed = self.closed(data) * CLOSED_SCALE
        joints = data.qpos[self.JOINTS], data.qvel[self.JOINTS]
        return np.concatenate([*joints, position, [np.cos(yaw), np.sin(yaw), closed, press]])

    def place(self, data: Any, pose: np.ndarray) -> None:
        """Puts the arm in a pose, [POSE_SIZE]. The gripper keeps still, since a pose does not hold its speed."""

        data.qpos[self.JOINTS], data.qvel[self.JOINTS] = pose[:6], pose[6:12]
        data.qpos[self.GRIPPER] = pose[17] / CLOSED_SCALE * self.CLOSED * self.LINKAGE

    def reach(self, position: np.ndarray, yaw: float, start: np.ndarray) -> np.ndarray:
        """Returns the joint angles, [6], near those of start that bring the gripper to a position and yaw."""

        flange_position, flange_rotation = np.empty(3), np.empty(4)
        down = np.array([0.0, np.cos(yaw / 2), np.sin(yaw / 2), 0.0])
        mujoco.mju_mulPose(flange_position, flange_rotation, position, down, *self._flange)
        angles: np.ndarray = self._ik.solve(flange_position, flange_rotation, start)
        return angles

    def control(self, data: Any, action: np.ndarray) -> np.ndarray:
        """Returns the motors' targets, [7], for an action: a move of the gripper from where it is now, [5]."""

        move = np.asarray(action, dtype=np.float64) * self.ACTION_SCALE
        position = np.clip(self.position(data) + move[:3], *self.WORKSPACE)
        joints = self.reach(position, self.yaw(data) + move[3], data.qpos[self.JOINTS])
        return np.append(joints, 255 * np.clip(self.closed(data) + move[4], 0, 1))


@functools.cache
def _arm_model() -> Any:
    """Returns the model of the arm alone, which the search for joint angles needs."""

    descriptions = pathlib.Path(ogbench.__file__).parent / "manipspace" / "descriptions"
    return mujoco.MjModel.from_xml_path(str(descriptions / "universal_robots_ur5e" / "ur5e.xml"))


def _flange(model: Any) -> tuple[np.ndarray, np.ndarray]:
    """Returns the position and quaternion of the arm's flange as seen from the point between the fingertips."""

    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    poses = []
    for name in ("ur5e/robotiq/pinch", "ur5e/attachment_site"):
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, data.site(name).xmat)
        poses.append((data.site(name).xpos, quaternion))
    inverse, flange = (np.empty(3), np.empty(4)), (np.empty(3), np.empty(4))
    mujoco.mju_negPose(*inverse, *poses[0])
    mujoco.mju_mulPose(*flange, *inverse, *poses[1])
    return flange


def ogbench_scene(env_class: Any, name: str) -> Any:
    """Returns one of OGBench's environments, whose model has the colours and the floor of the published frames."""

    scene = env_class(name, mode="data_collection", visualize_info=False, width=SIZE, height=SIZE)
    scene.reset(seed=0)  # compiles the model, sets the motors' gains and hides the marker of the goal
    model = scene.model
    for material in ("ur5e/robotiq/black", "ur5e/robotiq/pad_gray"):
        model.mat_rgba[model.material(material).id, :3] = 0.61, 0.28, 0.82  # the gripper is purple in those frames
    # MuJoCo 4 draws the lines between the floor's tiles two texels wide; this makes them one, as in the frames.
    grid = texels(model, "grid")
    row, column = grid.shape[0] // 2 - 1, grid.shape[1] // 2 - 1
    grid[row] = grid[row - 1]
    grid[:, column] = grid[:, column - 1]
    return scene


@functools.cache
def _model() -> Any:
    """Returns the MuJoCo model, which nothing changes after this and every copy shares."""

    return ogbench_scene(cube_env.CubeEnv, "single").model


def _yaw(quaternion: np.ndarray) -> float:
    w, x, y, z = quaternion
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class CubeEnv(gymnasium.Env):
    """An arm that picks a cube up and puts it down at a goal, which is not drawn.

    The state is the published "observation" column, [28]: the arm's pose as Arm describes it, then the cube's scaled
    position [3], its quaternion [4] and the cosine and sine of its yaw. "proprio" is the arm's part. Only the cube's
    position counts for success.
    """

    metadata = {"render_modes": ["rgb_array"]}
    render_mode = "rgb_array"
    STATE_SIZE = Arm.POSE_SIZE + 9
    CUBE_LIMITS = np.array([[0.3, -0.3, 0.02], [0.55, 0.3, 0.02]])  # starts and goals are drawn within these

    def __init__(self) -> None:
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.STATE_SIZE,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (5,), np.float32)
        self.model = self._model_of(np.zeros(self.STATE_SIZE))
        self.data: Any = mujoco.MjData(self.model)
        self.arm = Arm(self.model)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Draws a goal and a start from seed: the cube somewhere on the table and the arm above it, at rest.

        A start that is at the goal already is drawn again.
        """

        super().reset(seed=seed)
        self._set_goal_state(self._draw_state())
        self._draw_state()
        while self._at_goal():
            self._draw_state()
        info = self._info()
        return info["observation"], info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Sends the motors towards the place the action asks for and simulates PHYSICS_STEPS."""

        self.data.ctrl[:] = self.arm.control(self.data, action)
        self._simulate()
        info = self._info()
        return info["observation"], 0.0, self._at_goal(), False, info

    def render(self) -> np.ndarray:
        """Returns the frame, uint8 [SIZE, SIZE, 3]."""

        return canvas_of(self.model).draw(self.data, "front_pixels")

    def goal_frame(self) -> np.ndarray:
        """Returns the frame in the goal state, uint8 [SIZE, SIZE, 3]."""

        model = self._model_of(self.goal_state)
        canvas = canvas_of(model)
        self._place(model, canvas.data, self.goal_state)
        return canvas.draw(canvas.data, "front_pixels")

    def proprio(self) -> np.ndarray:
        """Returns the arm's pose, float32 [Arm.POSE_SIZE]."""

        return self.arm.read(self.data).astype(np.float32)

    def cube_position(self) -> np.ndarray:
        """Returns the centre of the cube, [3] metres."""

        position: np.ndarray = self.data.qpos[CUBE][:3]
        return position

    def cube_yaw(self) -> float:
        """Returns the cube's angle about the vertical."""

        return _yaw(self.data.qpos[CUBE][3:])

    def goal_position(self) -> np.ndarray:
        """Returns where the centre of the cube has to be, [3] metres."""

        position: np.ndarray = self.goal_state[Arm.POSE_SIZE :][:3] / POSITION_SCALE + ORIGIN
        return position

    def goal_yaw(self) -> float:
        """Returns the cube's angle about the vertical in the goal state, which has no part in success."""

        return _yaw(self.goal_state[Arm.POSE_SIZE :][3:7])

    def _model_of(self, state: np.ndarray) -> Any:
        """Returns the model that simulates and draws a state."""

        return _model()

    def _simulate(self) -> None:
        mujoco.mj_step(self.model, self.data, nstep=PHYSICS_STEPS)
        mujoco.mj_rnePostConstraint(self.model, self.data)  # the force on the finger

    def _at_goal(self) -> bool:
        return bool(np.linalg.norm(self.cube_position() - self.goal_position()) <= SUCCESS_DISTANCE)

    def _info(self) -> dict[str, Any]:
        state = self._state().astype(np.float32)
        return {"observation": state, "proprio": state[: Arm.POSE_SIZE]}

    def _state(self) -> np.ndarray:
        yaw, cube = self.cube_yaw(), (self.cube_position() - ORIGIN) * POSITION_SCALE
        return np.concatenate([self.arm.read(self.data), cube, self.data.qpos[CUBE][3:], [np.cos(yaw), np.sin(yaw)]])

    def _draw_state(self) -> np.ndarray:
        """Moves to a random state with the arm at rest above the table, and returns it."""

        arm_yaw, cube_yaw = self.np_random.uniform(-np.pi, np.pi, 2)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[Arm.JOINTS] = self.arm.reach(START, arm_yaw, Arm.HOME)
        position = self.np_random.uniform(*self.CUBE_LIMITS)
        self.data.qpos[CUBE] = *position, np.cos(cube_yaw / 2), 0, 0, np.sin(cube_yaw / 2)
        mujoco.mj_forward(self.model, self.data)
        return self._state()

    def _place(self, model: Any, data: Any, state: np.ndarray) -> None:
        """Puts a simulation of model in a state."""

        mujoco.mj_resetData(model, data)
        self.arm.place(data, state[: Arm.POSE_SIZE])
        cube = state[Arm.POSE_SIZE :]
        data.qpos[CUBE] = *(cube[:3] / POSITION_SCALE + ORIGIN), *cube[3:7]
        mujoco.mj_forward(model, data)

    def _set_state(self, state: Any) -> None:
        state = np.asarray(state, dtype=np.float64)
        self.model = self._model_of(state)
        self._place(self.model, self.data, state)

    def _set_goal_state(self, goal_state: Any) -> None:
        self.goal_state = np.asarray(goal_state, dtype=np.float64)
