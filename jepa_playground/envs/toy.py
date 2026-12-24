"""The toy disc world as a Gymnasium environment."""

from typing import Any

import gymnasium
import numpy as np
import torch
from gymnasium import spaces

from jepa_playground.envs import toy_world

SUCCESS_RADIUS = 0.1  # how close the disc must get to the goal


class ToyEnv(gymnasium.Env):
    """A red disc to move to a goal position. The observation is its position, in the info as "state" and "proprio"."""

    metadata = {"render_modes": ["rgb_array"]}
    render_mode = "rgb_array"

    def __init__(self) -> None:
        self.observation_space = spaces.Box(0.0, 1.0, (2,), np.float32)
        self.action_space = spaces.Box(-toy_world.MAX_STEP, toy_world.MAX_STEP, (2,), np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Draws a background, then a start and a goal, all from seed. The start is never at the goal."""

        super().reset(seed=seed)
        generator = torch.Generator()
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)
        self.background = toy_world.random_background(generator)
        positions = toy_world.MARGIN + torch.rand(2, 2, generator=generator) * (1 - 2 * toy_world.MARGIN)
        self.state, self.goal_state = positions.unbind(0)
        while self._at_goal():
            self.state = toy_world.MARGIN + torch.rand(2, generator=generator) * (1 - 2 * toy_world.MARGIN)
        return self.state.numpy(), self._info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.state = toy_world.step(self.state, torch.as_tensor(action, dtype=torch.float32))
        return self.state.numpy(), 0.0, self._at_goal(), False, self._info()

    def _at_goal(self) -> bool:
        return bool((self.state - self.goal_state).norm() < SUCCESS_RADIUS)

    def _info(self) -> dict[str, Any]:
        return {"state": self.state.numpy(), "proprio": self.proprio()}

    def render(self) -> np.ndarray:
        """Returns the frame, uint8 [SIZE, SIZE, 3]."""

        return self._draw(self.state)

    def goal_frame(self) -> np.ndarray:
        """Returns the frame with the disc at the goal, uint8 [SIZE, SIZE, 3]."""

        return self._draw(self.goal_state)

    def proprio(self) -> np.ndarray:
        """Returns the disc's position, float32 [2]."""

        return self.state.numpy()

    def _draw(self, position: torch.Tensor) -> np.ndarray:
        return (toy_world.draw(position, self.background) * 255).round().byte().permute(1, 2, 0).numpy()

    def _set_state(self, state: Any) -> None:
        self.state = torch.as_tensor(state, dtype=torch.float32)

    def _set_goal_state(self, goal_state: Any) -> None:
        self.goal_state = torch.as_tensor(goal_state, dtype=torch.float32)
