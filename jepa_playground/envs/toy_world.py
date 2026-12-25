"""Toy 2D reacher-type world: each frame comes with a state and the action between frames.

state = (x,y) of a red disc, in [0,1]
action = (dx, dy), the requested move, at most MAX_STEP per axis
frame = 64x64 RGB image of the disc on a background of random colours.
"""

import torch
from torch.utils.data import Dataset

from jepa_playground.data import IMAGENET_MEAN, IMAGENET_STD

SIZE = 64
RADIUS = 8  # pixels: big enough to cover several patches, so moving it matters to the loss
MAX_STEP = 0.1  # largest move per axis per step
MARGIN = RADIUS / SIZE  # keep the whole disc inside the frame


def random_background(generator: torch.Generator) -> torch.Tensor:
    """Grey canvas with 4 coloured boxes, shape [3, SIZE, SIZE] in [0, 1]."""

    canvas = torch.full((3, SIZE, SIZE), 0.45)
    for _ in range(4):
        top, left = torch.randint(0, SIZE - 12, (2,), generator=generator).tolist()
        height, width = torch.randint(6, 20, (2,), generator=generator).tolist()
        canvas[:, top : top + height, left : left + width] = torch.rand(3, 1, 1, generator=generator) * 0.6
    return canvas


def draw(states: torch.Tensor, background: torch.Tensor) -> torch.Tensor:
    """Draw the disc at each state. states [..., 2] -> frames [..., 3, SIZE, SIZE] in [0, 1]."""

    pixel = (torch.arange(SIZE) + 0.5) / SIZE
    x, y = states[..., 0, None, None], states[..., 1, None, None]  # [..., 1, 1]
    inside = ((pixel[None, :] - x) ** 2 + (pixel[:, None] - y) ** 2) < MARGIN**2  # [..., SIZE, SIZE]
    red = torch.tensor([0.9, 0.1, 0.1])[:, None, None]
    return torch.where(inside.unsqueeze(-3), red, background)


def render(states: torch.Tensor, background: torch.Tensor) -> torch.Tensor:
    """Draw the disc at each state. states [..., 2] -> normalised frames [..., 3, SIZE, SIZE]."""

    frames = draw(states, background)
    mean, std = torch.tensor(IMAGENET_MEAN)[:, None, None], torch.tensor(IMAGENET_STD)[:, None, None]
    return (frames - mean) / std


def step(states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Apply moves; the disc stops at the walls. states, actions [..., 2] -> next states [..., 2]."""

    return (states + actions.clamp(-MAX_STEP, MAX_STEP)).clamp(MARGIN, 1 - MARGIN)


class Trajectories(Dataset):
    """Random-action episodes, each of them one window. Item i is always the same episode (seeded by i)."""

    def __init__(self, num_episodes: int, num_frames: int, seed: int = 0) -> None:
        self.num_episodes = num_episodes
        self.num_frames = num_frames
        self.seed = seed

    def __len__(self) -> int:
        return self.num_episodes

    def episode_seed(self, index: int) -> int:
        """Returns what seeds episode index; its background is the first thing drawn from it."""

        return self.seed * 1_000_003 + index

    def sample(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the background [3, SIZE, SIZE], states [T, 2] and actions [T, 2] of episode index.

        Action t moves frame t to t + 1. The last is NaN, as it has no frame to lead to.
        """

        generator = torch.Generator().manual_seed(self.episode_seed(index))
        background = random_background(generator)
        actions = (torch.rand(self.num_frames - 1, 2, generator=generator) * 2 - 1) * MAX_STEP

        states = [MARGIN + torch.rand(2, generator=generator) * (1 - 2 * MARGIN)]
        for action in actions:
            states.append(step(states[-1], action))
        return background, torch.stack(states), torch.cat([actions, torch.full((1, 2), torch.nan)])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Returns "pixels" (normalised already, float32 [T, SIZE, SIZE, 3]), "action" and "state" (both [T, 2])."""

        background, states, actions = self.sample(index)
        return {"pixels": render(states, background).movedim(-3, -1), "action": actions, "state": states}


def episodes(num_episodes: int, num_frames: int, seed: int) -> list[dict[str, torch.Tensor]]:
    """Returns random-action episodes as columns, one dict per episode, for jepa_playground.data.episodes.

    Each has "pixels" (uint8 [T, SIZE, SIZE, 3]), "action" ([T, 2], NaN at the last step), "state" and "proprio"
    (both the disc's position, [T, 2]) and "seed" ([T], what an environment is reset with to get the background).
    """

    trajectories = Trajectories(num_episodes, num_frames, seed)
    result = []
    for index in range(num_episodes):
        background, states, actions = trajectories.sample(index)
        result.append(
            {
                "pixels": (draw(states, background) * 255).round().byte().permute(0, 2, 3, 1),
                "action": actions,
                "state": states,
                "proprio": states,
                "seed": torch.full((num_frames,), trajectories.episode_seed(index)),
            }
        )
    return result
