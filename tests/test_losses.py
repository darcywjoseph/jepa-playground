"""Tests for the I-JEPA and V-JEPA losses, gradient flow and target-encoder updates."""

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import nn

from jepa_playground import components, losses, targets
from jepa_playground.encoder import VisionTransformer
from jepa_playground.jepa import JEPA
from jepa_playground.predictor import Positions, RopeTransformerPredictor, TransformerPredictor

Loss = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
# Mean 0 and spread 1, so layer norm leaves it unchanged (up to its eps of 1e-5).
PATTERN = torch.tensor([1.0, -1.0, 1.0, -1.0])


class OffsetPredictor(nn.Module):
    """Predictor stand-in: the prediction at token n is PATTERN + offsets[n] on every number."""

    def __init__(self, offsets: torch.Tensor) -> None:
        super().__init__()
        self.offsets = offsets

    def forward(self, context: torch.Tensor, positions: Positions) -> torch.Tensor:
        return PATTERN + self.offsets[positions.target_idx][..., None]


def tiny_ijepa(
    embedding_dimension: int = 4,
    patch_size: int = 4,
    prediction_loss: Loss = losses.smooth_l1,
    target: targets.Target = targets.EMA,
    **parts: Any,
) -> JEPA:
    torch.manual_seed(0)
    vit = VisionTransformer(
        image_size=8, patch_size=patch_size, embedding_dimension=embedding_dimension, depth=1, num_heads=1
    )
    predictor = TransformerPredictor(
        vit.grid_size,
        embedding_dimension=embedding_dimension,
        dimension=embedding_dimension,
        depth=1,
        num_heads=1,
    )
    return JEPA(vit, predictor, prediction_loss, target, **parts)


def tiny_vjepa(
    use_rope: bool = False,
    embedding_dimension: int = 4,
    patch_size: int = 4,
    target: targets.Target = targets.EMA,
) -> JEPA:
    """V-JEPA, or with use_rope V-JEPA 2: the same model built from the 3D-RoPE parts."""

    torch.manual_seed(0)
    num_heads = 2 if use_rope else 1
    vit = components.ENCODERS["vit_rope" if use_rope else "vit"](
        image_size=8,
        patch_size=patch_size,
        embedding_dimension=embedding_dimension,
        depth=1,
        num_heads=num_heads,
        num_frames=4,
        tubelet_size=2,
    )
    predictor = (RopeTransformerPredictor if use_rope else TransformerPredictor)(
        vit.grid_size,
        embedding_dimension=embedding_dimension,
        dimension=embedding_dimension,
        depth=1,
        num_heads=num_heads,
        num_time_steps=vit.num_time_steps,
    )
    return JEPA(vit, predictor, losses.l1, target)


@pytest.mark.parametrize("name", list(components.PREDICTION_LOSSES))
def test_a_prediction_loss_is_float32_under_bf16_and_its_gradient_reaches_the_prediction(name: str) -> None:
    prediction = torch.randn(4, 8, generator=torch.Generator().manual_seed(0)).requires_grad_()

    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = components.PREDICTION_LOSSES[name](
            prediction.to(torch.bfloat16), torch.zeros(4, 8, dtype=torch.bfloat16)
        )
    loss.backward()

    assert loss.dtype == torch.float32
    assert prediction.grad is not None and prediction.grad.abs().sum() > 0


def test_the_target_encoder_needs_no_gradient() -> None:
    assert not any(param.requires_grad for param in tiny_ijepa().target_encoder.parameters())


@pytest.mark.parametrize("use_rope", [False, True], ids=["sincos", "rope"])
def test_an_encoder_with_a_class_token_is_refused(use_rope: bool) -> None:
    vit = components.ENCODERS["vit_rope" if use_rope else "vit"](
        image_size=8, patch_size=2, embedding_dimension=24, depth=1, num_heads=2, class_token=True
    )
    predictor = (RopeTransformerPredictor if use_rope else TransformerPredictor)(
        vit.grid_size, embedding_dimension=24, dimension=24, depth=1, num_heads=2
    )

    with pytest.raises(ValueError, match="class_token=False"):
        JEPA(vit, predictor, losses.l1)
