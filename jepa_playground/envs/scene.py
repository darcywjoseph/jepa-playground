"""A robot arm with a cube, a drawer, a window and their locks: OGBench's scene, seen as in the published episodes."""

import copy
import functools
from typing import Any

import mujoco
import numpy as np
from ogbench.manipspace.envs import scene_env

from jepa_playground.envs.cube import SUCCESS_DISTANCE, CubeEnv, ogbench_scene

# in qpos and qvel; of each pair the first belongs to the drawer and the second to the window.
BUTTONS, BUTTON_SPEEDS = slice(21, 23), slice(20, 22)
SLIDES, SLIDE_SPEEDS = slice(23, 25), slice(22, 24)
OPEN = np.array([-0.16, 0.2])  # where the drawer and the window are when they are open; shut is 0
PRESSED = -0.02  # a button that goes down past this, in metres, turns its lock
LOCKED_DAMPING = 1e6  # of a drawer or window that is locked, which hardly moves
HANDLES, HANDLE_YAWS = ("drawer_handle_center", "window_handle_center"), (0.0, np.pi / 2)
BUTTON_TOPS = ("btntop_0", "btntop_1")

# the state holds how far a button is down times BUTTON_SCALE, and where the drawer and window are times SLIDE_SCALES.
BUTTON_SCALE, SLIDE_SCALES = 120.0, np.array([18.0, 15.0])


@functools.cache
def _scene() -> Any:
    scene = ogbench_scene(scene_env.SceneEnv, "scene")
    scene.model.light("global").diffuse[:] = 0.6  # a little darker than OGBench's, as in the published frames
    return scene


@functools.cache
def _model(drawer_unlocked: bool, window_unlocked: bool) -> Any:
    """Returns the MuJoCo model with these locks, which nothing changes after this and every copy shares.

    What is locked shows in the friction of the drawer and window and in the colours of the buttons and handles, which
    all belong to the model.
    """

    scene = _scene()
    scene.set_state(scene.data.qpos.copy(), scene.data.qvel.copy(), np.array([drawer_unlocked, window_unlocked]))
    return copy.copy(scene.model)


def _parts(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the locks [2, 4] and slides [2, 2] of a state, which change it when they are written to."""

    return state[CubeEnv.STATE_SIZE :][:8].reshape(2, 4), state[CubeEnv.STATE_SIZE :][8:].reshape(2, 2)


class SceneEnv(CubeEnv):
    """The Cube environment with a drawer, a window and two buttons, each of which locks or unlocks one of those.

    The state is the published "observation" column, [40]: that of CubeEnv, then for the drawer's lock and the window's
    whether it is locked, whether it is unlocked and its button's scaled position and speed, then the scaled position
    and speed of the drawer and of the window. An episode succeeds when the cube, the locks, the drawer and the window
    are all where the goal state has them.
    """

    STATE_SIZE = CubeEnv.STATE_SIZE + 12
    # OGBench's limits, less the places where the handle of an open drawer or of the window is in the gripper's way.
    CUBE_LIMITS = np.array([[0.3, -0.02, 0.02], [0.45, 0.14, 0.02]])

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Draws a goal and a start from seed as CubeEnv does, and both again if the start is at the goal already."""

        drawn = super().reset(seed=seed, options=options)
        return self.reset() if self._at_goal() else drawn

    def unlocked(self) -> np.ndarray:
        """Returns whether the drawer and the window are unlocked, bool [2]."""

        free: np.ndarray = self.model.dof_damping[SLIDE_SPEEDS] < LOCKED_DAMPING
        return free

    def goal_unlocked(self) -> np.ndarray:
        """Returns whether they have to be unlocked, bool [2]."""

        unlocked: np.ndarray = _parts(self.goal_state)[0][:, 1] > 0.5
        return unlocked

    def slides(self) -> np.ndarray:
        """Returns where the drawer and the window are along their rails, [2] metres."""

        slides: np.ndarray = self.data.qpos[SLIDES]
        return slides

    def goal_slides(self) -> np.ndarray:
        """Returns where they have to be, [2] metres."""

        slides: np.ndarray = _parts(self.goal_state)[1][:, 0] / SLIDE_SCALES
        return slides

    def button_position(self, index: int) -> np.ndarray:
        """Returns the top of the button that turns the drawer's lock, 0, or the window's, 1, [3] metres."""

        position: np.ndarray = self.data.site(BUTTON_TOPS[index]).xpos
        return position

    def handle_position(self, index: int) -> np.ndarray:
        """Returns the middle of the handle of the drawer, 0, or the window, 1, [3] metres."""

        position: np.ndarray = self.data.site(HANDLES[index]).xpos
        return position

    def handle_goal(self, index: int) -> np.ndarray:
        """Returns where the handle is in the goal state, [3] metres."""

        rail: np.ndarray = self.data.xaxis[self.model.dof_jntid[SLIDE_SPEEDS][index]]
        return self.handle_position(index) + rail * (self.goal_slides() - self.slides())[index]

    def handle_yaw(self, index: int) -> float:
        """Returns the angle about the vertical at which the open gripper fits around the handle."""

        return HANDLE_YAWS[index]

    def _model_of(self, state: np.ndarray) -> Any:
        return _model(*(_parts(state)[0][:, 1] > 0.5).tolist())

    def _simulate(self) -> None:
        up = self.data.qpos[BUTTONS] > PRESSED
        super()._simulate()
        turned = up & (self.data.qpos[BUTTONS] <= PRESSED)
        self.model = _model(*(self.unlocked() ^ turned).tolist())
        mujoco.mj_forward(self.model, self.data)

    def _at_goal(self) -> bool:
        slid = np.abs(self.slides() - self.goal_slides()) <= SUCCESS_DISTANCE
        return super()._at_goal() and bool((slid & (self.unlocked() == self.goal_unlocked())).all())

    def _state(self) -> np.ndarray:
        state = np.concatenate([super()._state(), np.empty(12)])
        locks, slides = _parts(state)
        locks[:, 0], locks[:, 1] = ~self.unlocked(), self.unlocked()
        locks[:, 2], locks[:, 3] = self.data.qpos[BUTTONS] * BUTTON_SCALE, self.data.qvel[BUTTON_SPEEDS]
        slides[:, 0], slides[:, 1] = self.slides() * SLIDE_SCALES, self.data.qvel[SLIDE_SPEEDS]
        return state

    def _draw_state(self) -> np.ndarray:
        state = super()._draw_state()
        locks, slides = _parts(state)
        locks[:, 1] = self.np_random.integers(0, 2, 2)
        locks[:, 0] = 1 - locks[:, 1]
        slides[:, 0] = self.np_random.integers(0, 2, 2) * OPEN * SLIDE_SCALES
        self._set_state(state)
        return state

    def _place(self, model: Any, data: Any, state: np.ndarray) -> None:
        super()._place(model, data, state)
        locks, slides = _parts(state)
        data.qpos[BUTTONS], data.qvel[BUTTON_SPEEDS] = locks[:, 2] / BUTTON_SCALE, locks[:, 3]
        data.qpos[SLIDES], data.qvel[SLIDE_SPEEDS] = slides[:, 0] / SLIDE_SCALES, slides[:, 1]
        mujoco.mj_forward(model, data)
