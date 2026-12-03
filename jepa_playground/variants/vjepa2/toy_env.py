"""Toy 2D reacher-type world to stand in for robot data the true V-JEPA 2 trains on.

official implementation trains on 62 hours of DROID robot-arm videos.
Each frame comes with the arm's state and the action between frames.
This toy implementation keeps that structure:
    state = (x,y) of a red disc, in [0,1]
    action = (dx, dy), the requested move, at most MAX_STEP per axis
    frame = 64x64 RGB image of the disc on a background of random colours.
"""

import torch
from torch.utils.data import Dataset

from jepa_playground.utils.video_utils import IMAGENET_MEAN, IMAGENET_STD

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


def render(states: torch.Tensor, background: torch.Tensor) -> torch.Tensor:
    """Draw the disc at each state. states [..., 2] -> normalised frames [..., 3, SIZE, SIZE]."""

    pixel = (torch.arange(SIZE) + 0.5) / SIZE
    x, y = states[..., 0, None, None], states[..., 1, None, None]  # [..., 1, 1]
    inside = ((pixel[None, :] - x) ** 2 + (pixel[:, None] - y) ** 2) < MARGIN**2  # [..., SIZE, SIZE]
    red = torch.tensor([0.9, 0.1, 0.1])[:, None, None]
    frames = torch.where(inside.unsqueeze(-3), red, background)
    mean, std = torch.tensor(IMAGENET_MEAN)[:, None, None], torch.tensor(IMAGENET_STD)[:, None, None]
    return (frames - mean) / std


def step(states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Apply moves; the disc stops at the walls. states, actions [..., 2] -> next states [..., 2]."""

    return (states + actions.clamp(-MAX_STEP, MAX_STEP)).clamp(MARGIN, 1 - MARGIN)


class Trajectories(Dataset):
    """Random-action episodes. Item i is always the same episode (seeded by i)."""

    def __init__(self, num_episodes: int, num_frames: int, seed: int = 0) -> None:
        self.num_episodes = num_episodes
        self.num_frames = num_frames
        self.seed = seed

    def __len__(self) -> int:
        return self.num_episodes

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns frames [T, 3, SIZE, SIZE], states [T, 2] and actions [T - 1, 2] (action t moves frame t -> t+1)."""

        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + index)
        background = random_background(generator)
        actions = (torch.rand(self.num_frames - 1, 2, generator=generator) * 2 - 1) * MAX_STEP

        states = [MARGIN + torch.rand(2, generator=generator) * (1 - 2 * MARGIN)]
        for action in actions:
            states.append(step(states[-1], action))
        states_tensor = torch.stack(states)

        return render(states_tensor, background), states_tensor, actions
