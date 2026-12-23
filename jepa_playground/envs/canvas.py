"""What the MuJoCo environments share: frames of a simulation, and the pixels of a model's textures."""

import functools
import threading
from typing import Any

import mujoco
import numpy as np

SIZE = 224


class Canvas(threading.local):
    """A renderer for a model and a simulation to pose for it, one of each per thread that draws.

    An OpenGL context belongs to its thread. The copies of an environment share a canvas, since switching between a
    renderer for each would take far longer than drawing.
    """

    def __init__(self, model: Any) -> None:
        self.data: Any = mujoco.MjData(model)
        self._renderer = mujoco.Renderer(model, SIZE, SIZE)

    def draw(self, data: Any, camera: str) -> np.ndarray:
        """Returns the frame that a camera of the model sees of a simulation, uint8 [SIZE, SIZE, 3]."""

        self._renderer.update_scene(data, camera=camera)
        frame: np.ndarray = self._renderer.render()
        return frame


@functools.cache
def canvas_of(model: Any) -> Canvas:
    """Returns the canvas of a model, which every copy of an environment shares."""

    return Canvas(model)


def texels(model: Any, texture: str) -> np.ndarray:
    """Returns the pixels of a texture of the model, [H, W, C], which change it when they are written to."""

    entry = model.texture(texture)
    shape = int(entry.height[0]), int(entry.width[0]), int(entry.nchannel[0])
    pixels: np.ndarray = model.tex_data[int(entry.adr[0]) :][: np.prod(shape)].reshape(shape)
    return pixels
