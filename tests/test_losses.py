"""Tests for the I-JEPA and V-JEPA losses, gradient flow and target-encoder updates."""

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import nn

from jepa_playground import components, losses, targets
from jepa_playground.encoder import VisionTransformer
from jepa_playground.masking.block import MultiBlockMaskCollator
from jepa_playground.masking.tube import TubeMaskCollator
from jepa_playground.predictor import Predictor
from jepa_playground.variants.ijepa.model import IJEPA
from jepa_playground.variants.vjepa.model import VJEPA

Loss = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
# Mean 0 and spread 1, so layer norm leaves it unchanged (up to its eps of 1e-5).
PATTERN = torch.tensor([1.0, -1.0, 1.0, -1.0])


class ConstantEncoder(nn.Module):
    """Target-encoder stand-in: every token is 3 * PATTERN, which layer norm scales back to PATTERN."""

    def __init__(self, num_tokens: int) -> None:
        super().__init__()
        self.num_tokens = num_tokens

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (3.0 * PATTERN).expand(x.size(0), self.num_tokens, -1)


class OffsetPredictor(nn.Module):
    """Predictor stand-in: the prediction at token n is PATTERN + offsets[n] on every number."""

    def __init__(self, offsets: torch.Tensor) -> None:
        super().__init__()
        self.offsets = offsets

    def forward(
        self, context: torch.Tensor, context_idx: torch.Tensor, target_idx: torch.Tensor, mask_index: int = 0
    ) -> torch.Tensor:
        return PATTERN + self.offsets[target_idx][..., None]


def tiny_ijepa(
    embedding_dimension: int = 4,
    patch_size: int = 4,
    prediction_loss: Loss = losses.smooth_l1,
    target: targets.Target = targets.EMA,
    **parts: Any,
) -> IJEPA:
    torch.manual_seed(0)
    vit = VisionTransformer(
        image_size=8, patch_size=patch_size, embedding_dimension=embedding_dimension, depth=1, num_heads=1
    )
    predictor = Predictor(
        vit.grid_size,
        embedding_dimension=embedding_dimension,
        predictor_dimension=embedding_dimension,
        depth=1,
        num_heads=1,
    )
    return IJEPA(vit, predictor, prediction_loss, target, **parts)


def tiny_vjepa(
    use_rope: bool = False,
    embedding_dimension: int = 4,
    patch_size: int = 4,
    target: targets.Target = targets.EMA,
) -> VJEPA:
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
    predictor = components.PREDICTORS["transformer_rope" if use_rope else "transformer"](
        vit.grid_size,
        embedding_dimension=embedding_dimension,
        predictor_dimension=embedding_dimension,
        depth=1,
        num_heads=num_heads,
        num_time_steps=vit.num_time_steps,
    )
    return VJEPA(vit, predictor, losses.l1, target)


def test_ijepa_loss_is_smooth_l1_averaged_over_every_element() -> None:
    # Smooth L1 of the offsets 0.5, 1.0, 1.5, 2.0 for tokens 0..3: 0.5 * 0.5**2 = 0.125, then |d| - 0.5 = 0.5, 1.0, 1.5.
    # Each token is a target twice across the two blocks, so the mean over every element is 3.125 / 4.
    model = tiny_ijepa()
    model.add_module("target_encoder", ConstantEncoder(num_tokens=4))
    model.add_module("predictor", OffsetPredictor(torch.tensor([0.5, 1.0, 1.5, 2.0])))
    context_idx = torch.tensor([[2], [1]])
    target_idxs = [torch.tensor([[0, 1], [2, 3]]), torch.tensor([[1, 3], [0, 2]])]

    loss = model(torch.randn(2, 3, 8, 8), context_idx, target_idxs)["loss"]
    assert loss.item() == pytest.approx(0.78125, rel=1e-4)


def test_ijepa_loss_without_target_normalization_compares_with_the_encoders_own_numbers() -> None:
    # The target is 3 * PATTERN, so the offsets o of the test above give differences o - 2 and o + 2, two of each.
    # Smooth L1 averages them to 1.5, 1.5, 1.5625 and 1.75 for tokens 0..3, whose mean is 1.578125.
    model = tiny_ijepa(target_normalization=targets.TARGET_NORMALIZATIONS["none"])
    model.add_module("target_encoder", ConstantEncoder(num_tokens=4))
    model.add_module("predictor", OffsetPredictor(torch.tensor([0.5, 1.0, 1.5, 2.0])))
    target_idxs = [torch.tensor([[0, 1], [2, 3]]), torch.tensor([[1, 3], [0, 2]])]

    loss = model(torch.randn(2, 3, 8, 8), torch.tensor([[2], [1]]), target_idxs)["loss"]
    assert loss.item() == pytest.approx(1.578125)


def test_ijepa_loss_is_zero_when_the_prediction_is_the_normalised_target() -> None:
    model = tiny_ijepa()
    model.add_module("target_encoder", ConstantEncoder(num_tokens=4))
    model.add_module("predictor", OffsetPredictor(torch.zeros(4)))
    loss = model(torch.randn(2, 3, 8, 8), torch.tensor([[2], [1]]), [torch.tensor([[0, 1], [2, 3]])])["loss"]
    assert loss.item() == pytest.approx(0.0, abs=1e-8)


def test_ijepa_loss_over_several_blocks_is_the_mean_of_single_block_losses() -> None:
    # Real predictor: blocks are stacked along the batch, so each must stay paired with its own context row.
    model = tiny_ijepa(embedding_dimension=12, patch_size=2)
    torch.manual_seed(1)
    images = torch.randn(2, 3, 8, 8)
    context_idx = torch.tensor([[0, 1, 4, 5], [10, 11, 14, 15]])
    blocks = [torch.tensor([[2, 3], [8, 9]]), torch.tensor([[12, 13], [6, 7]])]

    single = [model(images, context_idx, [block])["loss"] for block in blocks]
    torch.testing.assert_close(model(images, context_idx, blocks)["loss"], (single[0] + single[1]) / 2)


def test_vjepa_loss_averages_l1_over_every_element_then_over_mask_types() -> None:
    # Every number of token k is off by (k + 1) / 4, so tokens 0..7 give 0.25, 0.5, ..., 2.0.
    # Mask type 1 (2 tokens a row): tokens 0..3 average 0.625.
    # Mask type 2 (4 tokens a row): tokens 4..7 average 1.625. Plain mean of the two: 1.125.
    # Pooling all tokens before averaging would give 1.29, and summing over the 4 numbers would give 4.5.
    model = tiny_vjepa()
    model.add_module("target_encoder", ConstantEncoder(num_tokens=8))
    model.add_module("predictor", OffsetPredictor(torch.arange(1, 9) / 4))
    context_idxs = [torch.tensor([[4], [5]]), torch.tensor([[0], [1]])]
    target_idxs = [torch.tensor([[0, 1], [2, 3]]), torch.tensor([[4, 5, 6, 7], [4, 5, 6, 7]])]

    loss = model(torch.randn(2, 3, 4, 8, 8), context_idxs, target_idxs)["loss"]
    assert loss.item() == pytest.approx(1.125, rel=1e-4)


def test_vjepa_loss_is_zero_when_the_prediction_is_the_normalised_target() -> None:
    # Layer norm's eps keeps the normalised target a hair under PATTERN: about 4 * 5e-6 per token.
    model = tiny_vjepa()
    model.add_module("target_encoder", ConstantEncoder(num_tokens=8))
    model.add_module("predictor", OffsetPredictor(torch.zeros(8)))
    loss = model(torch.randn(2, 3, 4, 8, 8), [torch.tensor([[4], [5]])], [torch.tensor([[0, 1], [2, 3]])])["loss"]
    assert loss.item() == pytest.approx(0.0, abs=1e-4)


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


def build(name: str) -> IJEPA | VJEPA:
    if name == "ijepa":
        return tiny_ijepa()
    return tiny_vjepa(use_rope=name == "vjepa2", embedding_dimension=24 if name == "vjepa2" else 4)


def loss_on_fixed_batch(model: IJEPA | VJEPA) -> torch.Tensor:
    torch.manual_seed(1)
    if isinstance(model, IJEPA):
        return model(torch.randn(2, 3, 8, 8), torch.tensor([[2], [1]]), [torch.tensor([[0, 1], [2, 3]])])["loss"]
    videos = torch.randn(2, 3, 4, 8, 8)
    return model(videos, [torch.tensor([[4, 7], [5, 6]])], [torch.tensor([[0, 1], [2, 3]])])["loss"]


MODELS = ["ijepa", "vjepa", "vjepa2"]


@pytest.mark.parametrize("name", MODELS)
def test_gradients_reach_context_encoder_and_predictor_but_not_the_target_encoder_even_unfrozen(name: str) -> None:
    model = build(name)
    assert not any(param.requires_grad for param in model.target_encoder.parameters())
    model.target_encoder.requires_grad_(True)
    loss_on_fixed_batch(model).backward()

    for param in [*model.context_encoder.parameters(), *model.predictor.parameters()]:
        assert param.grad is not None
    assert sum(p.grad.abs().sum() for p in model.context_encoder.parameters() if p.grad is not None) > 0
    for param in model.target_encoder.parameters():
        assert param.grad is None


@pytest.mark.parametrize("name", MODELS)
def test_target_encoder_starts_as_an_independent_copy_of_the_context_encoder(name: str) -> None:
    model = build(name)
    context = model.context_encoder.state_dict()
    target = {key: value.clone() for key, value in model.target_encoder.state_dict().items()}
    assert context.keys() == target.keys()
    for key in context:
        assert torch.equal(context[key], target[key])

    with torch.no_grad():
        for param in model.context_encoder.parameters():
            param.add_(1.0)
    for key, value in model.target_encoder.state_dict().items():
        assert torch.equal(value, target[key])


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize(("momentum", "becomes"), [(1.0, "target"), (0.0, "context")])
def test_update_target_encoder_moves_toward_the_context_encoder_by_momentum(
    name: str, momentum: float, becomes: str
) -> None:
    model = build(name)
    with torch.no_grad():
        for param in model.context_encoder.parameters():
            param.add_(torch.randn_like(param))
    expected = {
        "target": [p.clone() for p in model.target_encoder.parameters()],
        "context": [p.clone() for p in model.context_encoder.parameters()],
    }[becomes]

    model.update_target_encoder(momentum)
    for param, value in zip(model.target_encoder.parameters(), expected, strict=True):
        assert torch.equal(param, value)


def test_ijepa_loss_with_real_masks_is_finite_and_drops_after_one_step() -> None:
    model = tiny_ijepa(embedding_dimension=12, patch_size=2)
    collator = MultiBlockMaskCollator(4, num_target_blocks=2, target_scale=(0.15, 0.2))
    torch.manual_seed(1)
    images, _, context_idx, target_idxs = collator([(torch.randn(3, 8, 8), label) for label in range(2)])
    optimizer = torch.optim.AdamW([*model.context_encoder.parameters(), *model.predictor.parameters()], lr=1e-3)

    losses = []
    for _ in range(2):
        loss = model(images, context_idx, target_idxs)["loss"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert loss.ndim == 0
    assert torch.isfinite(torch.tensor(losses)).all()
    assert losses[1] < losses[0]


@pytest.mark.parametrize("use_rope", [False, True], ids=["vjepa", "vjepa2"])
def test_vjepa_loss_with_real_masks_is_finite_and_drops_after_one_step(use_rope: bool) -> None:
    model = tiny_vjepa(use_rope=use_rope, embedding_dimension=24, patch_size=2)
    collator = TubeMaskCollator(4, 2, num_blocks=(2, 1), spatial_scales=(0.15, 0.5))
    torch.manual_seed(1)
    videos, _, context_idxs, target_idxs = collator([(torch.randn(3, 4, 8, 8), label) for label in range(2)])
    optimizer = torch.optim.AdamW([*model.context_encoder.parameters(), *model.predictor.parameters()], lr=1e-3)

    losses = []
    for _ in range(2):
        loss = model(videos, context_idxs, target_idxs)["loss"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert loss.ndim == 0
    assert torch.isfinite(torch.tensor(losses)).all()
    assert losses[1] < losses[0]


@pytest.mark.parametrize("model", [IJEPA, VJEPA])
@pytest.mark.parametrize("use_rope", [False, True], ids=["sincos", "rope"])
def test_an_encoder_with_a_class_token_is_refused(model: type[IJEPA] | type[VJEPA], use_rope: bool) -> None:
    vit = components.ENCODERS["vit_rope" if use_rope else "vit"](
        image_size=8, patch_size=2, embedding_dimension=24, depth=1, num_heads=2, class_token=True
    )
    predictor = components.PREDICTORS["transformer_rope" if use_rope else "transformer"](
        vit.grid_size, embedding_dimension=24, predictor_dimension=24, depth=1, num_heads=2
    )

    with pytest.raises(ValueError, match="class_token=False"):
        model(vit, predictor, losses.l1)
