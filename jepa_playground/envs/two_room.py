"""A dot to move to a goal position, through the door of the wall between two rooms."""

# The task is the two-room world of PLDM (Sobal et al., 2025). The layout at 224 pixels, the way the agent stops at a
# wall and the success distance are those of stable-worldmodel (MIT: see LICENSE-stable-worldmodel in this folder),
# which the episodes LeWM publishes were collected in.

from typing import Any

import gymnasium
import numpy as np
from gymnasium import spaces

SIZE = 224
SPEED = 5.0  # pixels an action of length 1 moves
AGENT_RADIUS = 7.0
AGENT_COLOUR = (255, 0, 0)
BORDER = 14  # how far the outer walls are from the edge of the image
BORDER_WIDTH = 4
WALL_X = 112
WALL_HALF_WIDTH = 5
DOOR_Y = 49
DOOR_HALF_HEIGHT = 14
DOOR_MARGIN = 1.75  # the agent's centre may pass this far beyond the door's ends
STOP_SHORT = 0.5  # the gap an agent that ran into the wall is left with
SUCCESS_DISTANCE = 16.0
START_LOW, START_HIGH = BORDER, SIZE - BORDER - 1


def _rooms() -> np.ndarray:
    """Returns the frame without the agent, float32 [SIZE, SIZE, 3]."""

    frame = np.full((SIZE, SIZE, 3), 255, dtype=np.float32)
    frame[:, WALL_X - WALL_HALF_WIDTH : WALL_X + WALL_HALF_WIDTH + 1] = 0
    frame[DOOR_Y - DOOR_HALF_HEIGHT : DOOR_Y + DOOR_HALF_HEIGHT + 1] = 255
    for edge in (slice(BORDER - BORDER_WIDTH, BORDER), slice(SIZE - BORDER, SIZE - BORDER + BORDER_WIDTH)):
        frame[edge] = 0
        frame[:, edge] = 0
    return frame


ROOMS = _rooms()
PIXELS = np.arange(SIZE, dtype=np.float32)


class TwoRoom(gymnasium.Env):
    """A red dot to move to a goal position that is not drawn. The observation is its position, also "proprio"."""

    metadata = {"render_modes": ["rgb_array"]}
    render_mode = "rgb_array"

    def __init__(self) -> None:
        self.observation_space = spaces.Box(0.0, SIZE, (2,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Draws a start clear of the wall and a goal the start is not at, both inside the outer walls and from seed."""

        super().reset(seed=seed)
        clear = WALL_HALF_WIDTH + AGENT_RADIUS
        self.position = self._draw_position()
        while abs(self.position[0] - WALL_X) <= clear:
            self.position = self._draw_position()
        self.goal_state = self._draw_position()
        while self._at_goal():
            self.goal_state = self._draw_position()
        return self.position, {"proprio": self.position}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        move = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0) * np.float32(SPEED)
        low, high = BORDER + AGENT_RADIUS, SIZE - BORDER - AGENT_RADIUS
        x, y = np.clip(self.position + move, low, high)
        in_door = abs(y - DOOR_Y) <= DOOR_HALF_HEIGHT + DOOR_MARGIN
        reach = WALL_HALF_WIDTH + AGENT_RADIUS
        if not in_door:
            # the side the agent set out from decides where it stops, so a move never carries it through the wall.
            if self.position[0] < WALL_X and x > WALL_X - reach:
                x = WALL_X - reach - STOP_SHORT
            elif self.position[0] >= WALL_X and x < WALL_X + reach:
                x = WALL_X + reach + STOP_SHORT
        self.position = np.array([x, y], dtype=np.float32)
        return self.position, 0.0, self._at_goal(), False, {"proprio": self.position}

    def render(self) -> np.ndarray:
        """Returns the frame, uint8 [SIZE, SIZE, 3]."""

        return self._draw(self.position)

    def goal_frame(self) -> np.ndarray:
        """Returns the frame with the agent at the goal, uint8 [SIZE, SIZE, 3]."""

        return self._draw(self.goal_state)

    def proprio(self) -> np.ndarray:
        """Returns the agent's position, float32 [2]."""

        return self.position

    def _at_goal(self) -> bool:
        return bool(np.linalg.norm(self.position - self.goal_state) < SUCCESS_DISTANCE)

    def _draw_position(self) -> np.ndarray:
        return self.np_random.uniform(START_LOW, START_HIGH, 2).astype(np.float32)

    def _draw(self, position: np.ndarray) -> np.ndarray:
        # the agent is a Gaussian blob as wide as its radius, blended over the rooms.
        squared = (PIXELS - position[0]) ** 2 + ((PIXELS - position[1]) ** 2)[:, None]
        blob = np.exp(-squared / np.float32(2 * AGENT_RADIUS**2))
        blob = (blob / blob.max())[..., None]
        return (ROOMS * (1 - blob) + np.array(AGENT_COLOUR, dtype=np.float32) * blob).astype(np.uint8)

    def _set_state(self, state: Any) -> None:
        self.position = np.array(state, dtype=np.float32)

    def _set_goal_state(self, goal_state: Any) -> None:
        self.goal_state = np.array(goal_state, dtype=np.float32)
