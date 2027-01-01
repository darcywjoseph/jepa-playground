"""Tests for token gathering, patch embedding, the Vision Transformer encoder and the predictor."""

import math
import re
from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from torch import nn

from jepa_playground import losses
from jepa_playground.encoder import Block, PatchEmbedding, VisionTransformer, gather_tokens
from jepa_playground.jepa import JEPA
from jepa_playground.predictor import (
    BlockCausalPredictor,
    Positions,
    RopeTransformerPredictor,
    TransformerPredictor,
)
from jepa_playground.views import Mask

# image 8, patch 2: a 4x4 grid of 16 patches.
KEEP_IDX = torch.tensor([[0, 3, 5, 6, 9, 15], [1, 2, 4, 8, 13, 14]])


def randomise(model: nn.Module) -> None:
    """Replace the std-0.02 ViT initialisation with std 0.5, so attention is far from uniform."""
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0.0, 0.5)


def vit(depth: int, use_rope: bool = False, image_size: int = 8, num_frames: int = 1) -> VisionTransformer:
    torch.manual_seed(0)
    model = VisionTransformer(
        image_size=image_size,
        patch_size=2,
        embedding_dimension=24,
        depth=depth,
        num_heads=2,
        num_frames=num_frames,
        use_rope=use_rope,
    )
    randomise(model)
    return model


def images() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(2, 3, 8, 8)


def predictor(use_rope: bool = False) -> TransformerPredictor:
    # grid 2, so 4 positions; head dimension 12 leaves RoPE 4 numbers per axis.
    torch.manual_seed(0)
    part = RopeTransformerPredictor if use_rope else TransformerPredictor
    model = part(grid_size=2, embedding_dimension=24, dimension=24, depth=1, num_heads=2)
    randomise(model)
    return model


def test_gather_tokens_picks_each_rows_own_indices() -> None:
    x = torch.arange(16.0).view(2, 4, 2)
    idx = torch.tensor([[3, 0], [1, 2]])
    expected = torch.tensor([[[6.0, 7.0], [0.0, 1.0]], [[10.0, 11.0], [12.0, 13.0]]])
    assert torch.equal(gather_tokens(x, idx), expected)


def test_patch_tokens_come_out_in_row_major_order() -> None:
    embedding = PatchEmbedding(patch_size=2, input_channels=1, embedding_dimension=1)
    with torch.no_grad():
        embedding.projection.weight.fill_(0.25)  # mean of the 2x2 patch
        nn.init.zeros_(embedding.projection.bias)  # type: ignore[arg-type]
    patch_values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    image = patch_values.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1).view(1, 1, 4, 4)

    torch.testing.assert_close(embedding(image), torch.tensor([[[1.0], [2.0], [3.0], [4.0]]]))


def test_tube_tokens_come_out_time_then_row_then_column() -> None:
    embedding = PatchEmbedding(patch_size=2, input_channels=1, embedding_dimension=1, tubelet_size=2)
    with torch.no_grad():
        embedding.projection.weight.fill_(0.125)  # mean of the 2x2x2 tube
        nn.init.zeros_(embedding.projection.bias)  # type: ignore[arg-type]
    # tube (time t, row r, col c) holds the constant 100 t + 10 r + c.
    tube_values = torch.tensor([[[0.0, 1.0], [10.0, 11.0]], [[100.0, 101.0], [110.0, 111.0]]])
    clip = tube_values.repeat_interleave(2, 0).repeat_interleave(2, 1).repeat_interleave(2, 2).view(1, 1, 4, 4, 4)

    expected = torch.tensor([0.0, 1.0, 10.0, 11.0, 100.0, 101.0, 110.0, 111.0]).view(1, 8, 1)
    torch.testing.assert_close(embedding(clip), expected)


def test_without_attention_keeping_tokens_equals_gathering_the_full_output() -> None:
    model = vit(depth=0)
    torch.testing.assert_close(model(images(), KEEP_IDX), gather_tokens(model(images()), KEEP_IDX), rtol=0, atol=1e-6)


def test_with_attention_dropped_tokens_change_the_kept_outputs() -> None:
    model = vit(depth=2)
    difference = model(images(), KEEP_IDX) - gather_tokens(model(images()), KEEP_IDX)
    assert difference.abs().max() > 1e-3


@pytest.mark.parametrize("use_rope", [False, True], ids=["sincos", "rope"])
def test_permuting_keep_idx_permutes_the_outputs(use_rope: bool) -> None:
    model = vit(depth=2, use_rope=use_rope)
    order = torch.tensor([4, 0, 5, 2, 1, 3])
    torch.testing.assert_close(
        model(images(), KEEP_IDX[:, order]), model(images(), KEEP_IDX)[:, order], rtol=0, atol=1e-5
    )


@pytest.mark.parametrize("use_rope", [False, True], ids=["sincos", "rope"])
def test_output_depends_on_where_each_patch_sits(use_rope: bool) -> None:
    # Swap the first two patches of the image and their indices: each token keeps its content,
    # only its position changes, so the output must change.
    model = vit(depth=1, use_rope=use_rope)
    original = images()
    swapped = original.clone()
    swapped[..., 0:2, 0:2], swapped[..., 0:2, 2:4] = original[..., 0:2, 2:4], original[..., 0:2, 0:2]

    same_content = model(original, torch.tensor([[0, 1]]).expand(2, -1))
    moved = model(swapped, torch.tensor([[1, 0]]).expand(2, -1))
    assert (same_content - moved).abs().max() > 1e-3


@pytest.mark.parametrize("use_rope", [False, True], ids=["sincos", "rope"])
def test_a_sample_encodes_the_same_alone_or_in_a_batch(use_rope: bool) -> None:
    model = vit(depth=2, use_rope=use_rope).eval()
    torch.testing.assert_close(model(images()[:1], KEEP_IDX[:1])[0], model(images(), KEEP_IDX)[0], rtol=0, atol=1e-5)
    torch.testing.assert_close(model(images()[:1])[0], model(images())[0], rtol=0, atol=1e-5)


def test_only_the_sincos_model_stores_a_position_buffer() -> None:
    assert "position_embedding" in vit(depth=1).state_dict()
    assert "position_embedding" not in vit(depth=1, use_rope=True).state_dict()


@pytest.mark.parametrize(("saved", "loaded"), [((8, 1), (16, 1)), ((8, 4), (8, 8))], ids=["image_size", "num_frames"])
def test_rope_checkpoints_load_at_another_size_and_sincos_ones_do_not(
    saved: tuple[int, int], loaded: tuple[int, int]
) -> None:
    # (image_size, num_frames) pairs.
    state = vit(1, True, *saved).state_dict()
    target = vit(1, True, *loaded)
    for param in target.parameters():
        nn.init.zeros_(param)

    target.load_state_dict(state)
    for name, value in target.state_dict().items():
        assert torch.equal(value, state[name])
    with pytest.raises(RuntimeError, match="position_embedding"):
        vit(1, False, *loaded).load_state_dict(vit(1, False, *saved).state_dict())


def predictor_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Context tokens [2, 2, 24], context idx [2, 2] and target idx [2, 2] on a 2x2 grid."""
    torch.manual_seed(2)
    return torch.randn(2, 2, 24), torch.tensor([[0, 1], [2, 3]]), torch.tensor([[2, 3], [0, 1]])


@pytest.mark.parametrize("use_rope", [False, True], ids=["sincos", "rope"])
def test_predictor_gives_one_prediction_per_target_whatever_their_order(use_rope: bool) -> None:
    model = predictor(use_rope)
    context, context_idx, target_idx = predictor_inputs()
    prediction = model(context, Positions(context_idx, target_idx))

    assert prediction.shape == (2, 2, 24)
    flipped = model(context, Positions(context_idx, target_idx.flip(1)))
    torch.testing.assert_close(flipped, prediction.flip(1), rtol=0, atol=1e-5)


@pytest.mark.parametrize("use_rope", [False, True], ids=["sincos", "rope"])
def test_predictor_tells_target_positions_apart(use_rope: bool) -> None:
    # Every target starts as the same mask token, so only its position can make the two predictions differ.
    model = predictor(use_rope)
    context, context_idx, target_idx = predictor_inputs()
    prediction = model(context, Positions(context_idx, target_idx))
    assert (prediction[:, 0] - prediction[:, 1]).abs().max() > 1e-3


@pytest.mark.parametrize("use_rope", [False, True], ids=["sincos", "rope"])
def test_predictor_output_depends_on_the_context(use_rope: bool) -> None:
    model = predictor(use_rope)
    context, context_idx, target_idx = predictor_inputs()
    difference = model(context, Positions(context_idx, target_idx)) - model(
        context + 1.0, Positions(context_idx, target_idx)
    )
    assert difference.abs().max() > 1e-3


def test_predictor_gradients_reach_the_mask_token_and_the_input_projection() -> None:
    model = predictor()
    context, context_idx, target_idx = predictor_inputs()
    model(context, Positions(context_idx, target_idx)).pow(2).sum().backward()

    for param in (model.mask_token, model.input_projection.weight):
        assert param.grad is not None
        assert param.grad.abs().sum() > 0


def test_image_model_with_a_dimension_not_divisible_by_four_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="divisible by 4"):
        VisionTransformer(image_size=8, patch_size=4, embedding_dimension=6, depth=1, num_heads=1)


def test_rope_model_with_heads_too_small_to_hold_three_axes_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match=r"RoPE needs at least 6 .* or lower the number of heads"):
        VisionTransformer(
            image_size=8, patch_size=4, embedding_dimension=12, depth=1, num_heads=3, num_frames=4, use_rope=True
        )


def block_causal(**sizes: int) -> BlockCausalPredictor:
    return BlockCausalPredictor(action_dimension=2, state_dimension=2, **sizes)


@pytest.mark.parametrize("build", [RopeTransformerPredictor, block_causal])
def test_rope_predictor_with_heads_too_small_names_its_own_number_of_heads(build: Callable[..., nn.Module]) -> None:
    with pytest.raises(ValueError, match=r"RoPE needs at least 6 .* or lower the number of heads"):
        build(grid_size=2, embedding_dimension=12, dimension=12, depth=1, num_heads=3)


def test_rope_model_with_six_numbers_per_head_is_accepted() -> None:
    VisionTransformer(
        image_size=8, patch_size=4, embedding_dimension=12, depth=1, num_heads=2, num_frames=4, use_rope=True
    )


@pytest.mark.parametrize("use_rope", [False, True])
def test_image_of_the_wrong_size_is_refused(use_rope: bool) -> None:
    model = VisionTransformer(
        image_size=8, patch_size=4, embedding_dimension=12, depth=1, num_heads=2, use_rope=use_rope
    )
    with pytest.raises(ValueError, match=r"input is \(16, 16\) .*\(8, 8\)\. Check model\.image_size and num_frames"):
        model(torch.zeros(1, 3, 16, 16))


@pytest.mark.parametrize("size", [(9, 9), (8, 9)], ids=["cropped", "non-square"])
def test_an_image_the_patch_embedding_would_crop_to_the_right_size_is_refused(size: tuple[int, int]) -> None:
    model = VisionTransformer(image_size=8, patch_size=4, embedding_dimension=12, depth=1, num_heads=2)
    with pytest.raises(ValueError, match=re.escape(f"input is {size} but the model was built for (8, 8)")):
        model(torch.zeros(1, 3, *size))


@pytest.mark.parametrize(
    ("sizes", "match"),
    [({"image_size": 10}, "image_size"), ({"num_frames": 5, "tubelet_size": 2}, "num_frames")],
)
def test_sizes_that_do_not_fill_whole_patches_are_refused_at_construction(sizes: dict[str, int], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        VisionTransformer(**{"image_size": 8, "patch_size": 4, "embedding_dimension": 12, "depth": 1, **sizes})  # type: ignore[arg-type]


def test_clip_with_the_wrong_number_of_frames_is_refused() -> None:
    model = VisionTransformer(
        image_size=8, patch_size=4, embedding_dimension=12, depth=1, num_heads=2, num_frames=4, use_rope=True
    )
    with pytest.raises(ValueError, match=re.escape("input is (8, 8, 8) but the model was built for (4, 8, 8)")):
        model(torch.zeros(1, 3, 8, 8, 8))


def class_token_model(embedding_dimension: int = 16, **kwargs: Any) -> VisionTransformer:
    torch.manual_seed(0)
    return VisionTransformer(
        image_size=8, patch_size=4, embedding_dimension=embedding_dimension, depth=2, num_heads=2, **kwargs
    )  # type: ignore[arg-type]


def test_a_class_token_comes_first_and_is_kept_when_patches_are_masked() -> None:
    model = class_token_model(class_token=True)
    images = torch.randn(3, 3, 8, 8)

    assert model(images).shape == (3, 1 + 4, 16)
    assert model(images, keep_idx=torch.tensor([[0, 3]] * 3)).shape == (3, 1 + 2, 16)


def test_the_class_token_is_learned_and_its_output_depends_on_the_image() -> None:
    model = class_token_model(class_token=True)
    images = torch.randn(2, 3, 8, 8)

    output = model(images)[:, 0]
    # Sum one feature only: the final LayerNorm makes the sum over all features a constant.
    output[:, 0].sum().backward()

    assert not torch.allclose(output[0], output[1])
    assert model.class_token is not None and model.class_token.grad is not None
    assert model.class_token.grad.abs().sum() > 0


def test_a_model_without_a_class_token_or_drop_path_has_the_weights_it_always_had() -> None:
    plain, with_token = class_token_model(), class_token_model(class_token=True, drop_path=0.1)

    assert plain.class_token is None
    assert with_token.state_dict().keys() - plain.state_dict().keys() == {"class_token"}


@pytest.mark.parametrize("use_rope", [False, True])
def test_a_class_token_ignores_the_order_patches_are_listed_in_but_not_where_they_sit(use_rope: bool) -> None:
    torch.manual_seed(0)
    model = VisionTransformer(
        image_size=8, patch_size=4, embedding_dimension=24, depth=2, num_heads=2, use_rope=use_rope, class_token=True
    )
    images = torch.randn(2, 3, 8, 8)
    order = torch.tensor([[2, 0, 3, 1]] * 2)

    whole, reordered = model(images), model(images, keep_idx=order)
    moved = model(images.flip(-1))

    assert torch.allclose(reordered[:, 0], whole[:, 0], atol=1e-6)
    assert torch.allclose(reordered[:, 1:], whole[:, 1:][:, order[0]], atol=1e-6)
    # a mirrored image holds other patches in other places.
    assert not torch.allclose(moved[:, 0], whole[:, 0], atol=1e-4)


def test_drop_path_rises_linearly_over_the_blocks_and_only_acts_in_training() -> None:
    plain, dropping = class_token_model(), class_token_model(drop_path=0.5)
    images = torch.randn(64, 3, 8, 8)

    assert [cast(Block, block).drop_path.p for block in dropping.blocks] == [0.0, 0.5]
    dropping.train()
    assert not torch.equal(dropping(images), plain(images))
    dropping.eval()
    assert torch.equal(dropping(images), plain(images))


@pytest.mark.parametrize("use_rope", [False, True])
def test_learned_positions_are_trained_and_tell_patches_apart(use_rope: bool) -> None:
    model = class_token_model(learned_positions=True, use_rope=use_rope, embedding_dimension=24)
    image = torch.randn(1, 3, 4, 4).repeat(1, 1, 2, 2)  # four identical patches

    tokens = model(image)
    tokens[..., 0].sum().backward()

    assert isinstance(model.position_embedding, nn.Parameter) and model.position_embedding.shape == (1, 4, 24)
    assert model.position_embedding.grad is not None and model.position_embedding.grad.abs().sum() > 0
    assert not torch.allclose(tokens[0, 0], tokens[0, 1], atol=1e-4)


@pytest.mark.parametrize(
    "build",
    [
        lambda: VisionTransformer(image_size=32, patch_size=8, embedding_dimension=192, depth=3, num_heads=3),
        lambda: TransformerPredictor(grid_size=4, embedding_dimension=192, dimension=192, depth=3, num_heads=3),
        lambda: block_causal(grid_size=4, embedding_dimension=192, dimension=192, depth=3, num_heads=3),
    ],
)
def test_each_block_starts_with_its_output_weights_shrunk_by_its_depth(build: Any) -> None:
    torch.manual_seed(0)
    model = build()

    for layer, block in enumerate(cast(list[Block], model.blocks), start=1):
        expected = 0.02 / math.sqrt(2 * layer)
        assert block.attention.project.weight.std().item() == pytest.approx(expected, rel=0.05)
        assert cast(nn.Linear, block.mlp[-1]).weight.std().item() == pytest.approx(expected, rel=0.05)
        assert block.attention.qkv.weight.std().item() == pytest.approx(0.02, rel=0.05)


def test_an_unrescaled_encoder_keeps_std_002_in_every_block() -> None:
    torch.manual_seed(0)
    model = VisionTransformer(image_size=32, patch_size=8, embedding_dimension=192, depth=3, num_heads=3, rescale=False)

    blocks = cast(list[Block], model.blocks)
    assert [round(block.attention.project.weight.std().item(), 3) for block in blocks] == [0.02] * 3


@pytest.mark.parametrize("num_frames", [1, 4])
def test_the_patch_embedding_starts_at_std_002_with_zero_bias(num_frames: int) -> None:
    torch.manual_seed(0)
    model = VisionTransformer(
        image_size=32, patch_size=8, embedding_dimension=192, depth=1, num_heads=3, num_frames=num_frames
    )
    weights = model.state_dict()

    assert weights["patch_embedding.projection.weight"].std().item() == pytest.approx(0.02, rel=0.05)
    assert torch.equal(weights["patch_embedding.projection.bias"], torch.zeros(192))


def test_vjepa_trains_one_mask_token_per_mask() -> None:
    torch.manual_seed(0)
    encoder = VisionTransformer(image_size=8, patch_size=4, embedding_dimension=24, depth=1, num_heads=2, num_frames=4)
    predictor = TransformerPredictor(
        encoder.grid_size, 24, 24, depth=1, num_heads=2, num_time_steps=2, num_mask_tokens=2, zero_init_mask_tokens=True
    )
    model = JEPA(encoder, predictor, losses.l1)
    videos = torch.randn(2, 3, 4, 8, 8)
    first, second = torch.tensor([[0, 1, 2, 3]] * 2), torch.tensor([[4, 5, 6, 7]] * 2)
    assert torch.equal(predictor.mask_token, torch.zeros(2, 1, 24))

    model(videos, [Mask(first, [second])])["loss"].backward()
    token_grad = predictor.mask_token.grad
    assert token_grad is not None and token_grad[0].abs().sum() > 0 and token_grad[1].abs().sum() == 0

    model.zero_grad()
    model(videos, [Mask(first, [second]), Mask(second, [first])])["loss"].backward()
    token_grad = predictor.mask_token.grad
    assert token_grad is not None and token_grad[0].abs().sum() > 0 and token_grad[1].abs().sum() > 0
