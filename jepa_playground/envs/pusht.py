"""A T-shaped block to push to a goal pose: Diffusion Policy's Push-T, with the goal and the actions of DINO-WM."""

# The table, the T and the way they are drawn are those of Diffusion Policy (Chi et al., 2023), whose drawing follows
# pymunk's pygame_util. The goal state, the relative actions and the success rule are those of DINO-WM (Zhou et al.,
# 2024). Both are MIT: see LICENSE-diffusion-policy and LICENSE-dino-wm in this folder.

from collections.abc import Sequence
from typing import Any

import cv2
import gymnasium
import numpy as np
import pygame
import pymunk
from gymnasium import spaces
from pymunk.space_debug_draw_options import SpaceDebugColor

SIZE = 224  # of a frame
TABLE = 512  # the side of the table, in the pixels every position is given in
ACTION_SCALE = 100  # how far an action of length 1 puts the agent's target from the agent
PHYSICS_STEPS, PHYSICS_DT = 10, 0.01  # per environment step
STIFFNESS, DAMPING = 100, 20  # of the controller that pulls the agent to its target
AGENT_RADIUS = 15
# the two boxes of the T about its origin, the middle of the bar's outer edge.
BAR = [(-60, 30), (60, 30), (60, 0), (-60, 0)]
STEM = [(-15, 30), (-15, 120), (15, 120), (15, 30)]
WALLS = [((5, 506), (5, 5)), ((5, 5), (506, 5)), ((506, 5), (506, 506)), ((5, 506), (506, 506))]
OUTLINE_POSE = 256, 256, np.pi / 4  # of the green T every frame shows, which is no goal
AGENT_STARTS, BLOCK_STARTS = (50, 450), (100, 400)  # the range of x and of y a reset draws from
SUCCESS_DISTANCE = 20  # how close the agent and the block together must get to the goal, as one vector [4]
SUCCESS_ANGLE = np.pi / 9  # how close the block's angle must get


def at_goal(state: np.ndarray, goal_state: np.ndarray) -> bool:
    """Returns whether a state [7] is near enough to a goal state [7] to count as success."""

    turn = (goal_state[4] - state[4] + np.pi) % (2 * np.pi) - np.pi
    return bool(np.linalg.norm(goal_state[:4] - state[:4]) < SUCCESS_DISTANCE and abs(turn) < SUCCESS_ANGLE)


class _Painter(pymunk.SpaceDebugDrawOptions):
    """Draws the shapes of a space on a surface as the published frames show them."""

    def __init__(self, surface: pygame.Surface) -> None:
        super().__init__()
        self.surface = surface

    def draw_circle(
        self, pos: Any, angle: float, radius: float, outline_color: SpaceDebugColor, fill_color: SpaceDebugColor
    ) -> None:
        centre = round(pos[0]), round(pos[1])
        pygame.draw.circle(self.surface, fill_color.as_int(), centre, round(radius))
        pygame.draw.circle(self.surface, _lighter(fill_color), centre, round(radius - 4))

    def draw_segment(self, a: Any, b: Any, color: SpaceDebugColor) -> None:
        pygame.draw.aalines(self.surface, color.as_int(), False, [_pixel(a), _pixel(b)])

    def draw_fat_segment(
        self, a: Any, b: Any, radius: float, outline_color: SpaceDebugColor, fill_color: SpaceDebugColor
    ) -> None:
        start, end = _pixel(a), _pixel(b)
        colour = fill_color.as_int()
        pygame.draw.lines(self.surface, colour, False, [start, end], round(2 * radius))
        across = np.abs([end[1] - start[1], end[0] - start[0]])
        if across.any():
            across = np.round(across * radius / np.linalg.norm(across))
            corners = [start - across, start + across, end + across, end - across]
            pygame.draw.polygon(self.surface, colour, [tuple(corner) for corner in corners])
            pygame.draw.circle(self.surface, colour, start, round(radius))
            pygame.draw.circle(self.surface, colour, end, round(radius))

    def draw_polygon(
        self, verts: Sequence[Any], radius: float, outline_color: SpaceDebugColor, fill_color: SpaceDebugColor
    ) -> None:
        pygame.draw.polygon(self.surface, _lighter(fill_color), [_pixel(corner) for corner in verts])
        for a, b in zip(verts, [*verts[1:], verts[0]], strict=True):
            self.draw_fat_segment(a, b, 2, fill_color, fill_color)


def _pixel(point: Any) -> tuple[int, int]:
    return round(point[0]), round(point[1])


def _lighter(colour: SpaceDebugColor) -> tuple[int, ...]:
    return SpaceDebugColor(*np.minimum(1.2 * np.array(colour, dtype=np.float32), 255)).as_int()


class PushT(gymnasium.Env):
    """A disc that pushes a T across a table until both are where a goal state has them.

    The state is the agent's position, the block's position and angle, and the agent's velocity, [7]. An action
    is where the agent should head, relative to where it is.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}
    render_mode = "rgb_array"

    def __init__(self) -> None:
        self.observation_space = spaces.Dict(
            {
                "proprio": spaces.Box(-np.inf, np.inf, (4,), np.float64),
                "state": spaces.Box(-np.inf, np.inf, (7,), np.float64),
            }
        )
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Draws a start and a goal from seed, unless options gives one as "state" or "goal_state"."""

        super().reset(seed=seed)
        self._build()
        options = options or {}
        state, goal_state = (options.get(key, self._draw_state()) for key in ("state", "goal_state"))
        self._set_state(goal_state)
        self._set_goal_state(goal_state)
        self._goal_frame = self.render()
        self._set_state(state)
        return self._observation(), {}

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        target = self.agent.position + pymunk.Vec2d(*(action * ACTION_SCALE))
        for _ in range(PHYSICS_STEPS):
            pull = STIFFNESS * (target - self.agent.position) - DAMPING * self.agent.velocity
            self.agent.velocity += pull * PHYSICS_DT
            self.space.step(PHYSICS_DT)
        return self._observation(), 0.0, self._at_goal(), False, {}

    def render(self) -> np.ndarray:
        """Returns the frame, uint8 [SIZE, SIZE, 3]."""

        surface = pygame.Surface((TABLE, TABLE))
        surface.fill("white")
        outline = pymunk.Transform.translation(*OUTLINE_POSE[:2]).rotated(OUTLINE_POSE[2])
        for box in (BAR, STEM):
            pygame.draw.polygon(surface, "LightGreen", [_pixel(outline @ corner) for corner in box])
        self.space.debug_draw(_Painter(surface))
        table = np.transpose(pygame.surfarray.pixels3d(surface), (1, 0, 2))
        frame: np.ndarray = cv2.resize(table, (SIZE, SIZE))
        return frame

    def goal_frame(self) -> np.ndarray:
        """Returns the frame at the goal state the last reset had, uint8 [SIZE, SIZE, 3]."""

        return self._goal_frame

    def proprio(self) -> np.ndarray:
        """Returns the agent's position and velocity, [4]."""

        return np.array([*self.agent.position, *self.agent.velocity])

    def _at_goal(self) -> bool:
        return at_goal(self._observation()["state"], self.goal_state)

    def _observation(self) -> dict[str, np.ndarray]:
        block = [*self.block.position, self.block.angle % (2 * np.pi)]
        state = np.array([*self.agent.position, *block, *self.agent.velocity])
        return {"proprio": self.proprio(), "state": state}

    def _draw_state(self) -> np.ndarray:
        position = [self.np_random.uniform(*AGENT_STARTS, 2), self.np_random.uniform(*BLOCK_STARTS, 2)]
        return np.concatenate([*position, self.np_random.uniform(-2 * np.pi, 2 * np.pi, 1), np.zeros(2)])

    def _build(self) -> None:
        """Makes a new table with its walls, the agent and the block."""

        self.space = pymunk.Space()
        self.space.damping = 0  # a body keeps none of its velocity, so the block moves only while it is pushed
        for a, b in WALLS:
            wall = pymunk.Segment(self.space.static_body, a, b, 2)
            wall.color = pygame.Color("LightGray")
            self.space.add(wall)
        # the agent goes where its velocity takes it, and the block cannot push it back.
        self.agent = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        disc = pymunk.Circle(self.agent, AGENT_RADIUS)
        disc.color = pygame.Color("RoyalBlue")
        self.space.add(self.agent, disc)
        # Diffusion Policy gives the stem the bar's moment, and the published episodes were simulated that way.
        self.block = pymunk.Body(1, 2 * pymunk.moment_for_poly(1, BAR))
        boxes = [pymunk.Poly(self.block, box) for box in (BAR, STEM)]
        for box in boxes:
            box.color = pygame.Color("LightSlateGray")
        self.block.center_of_gravity = (boxes[0].center_of_gravity + boxes[1].center_of_gravity) / 2
        self.space.add(self.block, *boxes)

    def _set_state(self, state: Any) -> None:
        state = np.asarray(state, dtype=np.float64).tolist()
        self.agent.velocity = state[5:7]
        self.agent.position = state[:2]
        # the angle before the position: a body turns about its centre of gravity, which moves its origin.
        self.block.angle = state[4]
        self.block.position = state[2:4]
        # move the shapes with their bodies, which only a step of the physics does by itself.
        for body in (self.agent, self.block):
            self.space.reindex_shapes_for_body(body)

    def _set_goal_state(self, goal_state: Any) -> None:
        self.goal_state = np.asarray(goal_state, dtype=np.float64)
