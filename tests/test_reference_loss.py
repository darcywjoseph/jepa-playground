"""The loss and gradients of the masked methods under each setting, beside the same computation written out in full."""

from collections.abc import Iterable
from typing import Any

import pytest
import torch
from torch import nn

from jepa_playground.encoder import VisionTransformer
from jepa_playground.predictor import Positions, RopeTransformerPredictor, TransformerPredictor
from jepa_playground.variants.ijepa import train as ijepa_train
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa2 import train as vjepa2_train
from tests.conftest import IJEPA_CONFIG, shipped_config
from tests.test_train_smoke import VJEPA2_CONFIG, VJEPA_CONFIG

# a 2 by 2 grid of patches, in two time steps for a clip. RoPE needs 6 numbers per head.
SIZES = """model.image_size=8 model.patch_size=4 model.embedding_dimension=24 model.depth=1 model.num_heads=2
    model.predictor_dimension=36 model.predictor_depth=2 model.predictor_num_heads=3""".split()
PROJECTOR = ["model.projector=mlp", "model.projector_hidden=[9]", "model.projector_dimension=7"]
VICREG = ["loss.regularizer=vicreg", "loss.regularizer_weight=0.3"]
SIGREG = ["loss.regularizer=sigreg", "loss.regularizer_weight=0.3", "loss.sigreg_num_slices=5"]
BOTH = ["loss.regularizer_input=context_and_target", "loss.target=backprop"]
UNNORMALIZED = ["loss.target_normalization=none"]
SETTINGS = {
    "shipped": [],
    "unnormalized": UNNORMALIZED,
    "projector": PROJECTOR,
    "projector-relu": [*PROJECTOR, "model.projector_activation=relu", *UNNORMALIZED],
    "projector-context": [*PROJECTOR, *VICREG, "loss.target=stopgrad"],
    "projector-context-ema": [*PROJECTOR, *SIGREG, *UNNORMALIZED],
    "projector-both": [*PROJECTOR, *SIGREG, *BOTH],
    "both": [*VICREG, *BOTH],
}
# (the visible tokens, the blocks to predict) of each mask, for four inputs.
IMAGE_MASKS = [([[3, 1], [2, 0], [0, 1], [1, 2]], [[[0], [1], [2], [3]], [[2], [3], [3], [0]]])]
CLIP_MASKS = [
    ([[4, 7], [5, 6], [0, 1], [2, 7]], [[[0, 1, 2], [2, 3, 4], [4, 5, 6], [1, 3, 5]]]),
    ([[1, 2, 6], [0, 3, 5], [2, 4, 7], [0, 5, 6]], [[[0], [7], [3], [4]]]),
]
STEP, MOMENTUM = 3, 0.75


def build(name: str, chosen: list[str]) -> tuple[Any, dict[str, Any]]:
    """Returns the method's model and the config it was built from."""

    torch.manual_seed(0)
    if name == "ijepa":
        config = shipped_config(IJEPA_CONFIG, [*SIZES, *chosen])
        return ijepa_train.build_model(config), config
    if name == "vjepa":
        config = shipped_config(VJEPA_CONFIG, [*SIZES, "model.num_frames=4", *chosen])
    else:
        overrides = [*SIZES, "phases.pretrain.num_frames=4", *chosen]
        config = vjepa2_train.as_vjepa(shipped_config(VJEPA2_CONFIG, overrides), "pretrain")
    return vjepa_train.build_model(config), config


def standardized(x: torch.Tensor, dim: int) -> torch.Tensor:
    return (x - x.mean(dim, keepdim=True)) / (x.var(dim, correction=0, keepdim=True) + 1e-5).sqrt()


def vicreg(x: torch.Tensor) -> torch.Tensor:
    covariance = torch.cov(x.T)
    spread = (1 - (covariance.diagonal() + 1e-4).sqrt()).clamp(min=0).mean()
    return 25 * spread + (covariance.square().sum() - covariance.diagonal().square().sum()) / x.size(1)


def sigreg(x: torch.Tensor, num_slices: int) -> torch.Tensor:
    directions = torch.randn(x.size(1), num_slices, generator=torch.Generator().manual_seed(STEP))
    slices = x @ nn.functional.normalize(directions, dim=0)
    t = torch.linspace(0, 3, 17)
    normal = torch.exp(-t.square() / 2)
    angles = slices[..., None] * t
    distance = (torch.exp(1j * angles).mean(dim=0) - normal).abs().square()
    return 2 * len(x) * torch.trapezoid(distance * normal, t).mean()


class Reference(nn.Module):
    """A model's trained weights: an encoder, those of a projector with one hidden layer or none, and a predictor."""

    def __init__(self, model: Any, config: dict[str, Any]) -> None:
        super().__init__()
        sizes, is_clip = config["model"], "num_frames" in config["model"]
        use_rope = sizes["encoder"] == "vit_rope"
        self.encoder = VisionTransformer(
            8,
            4,
            embedding_dimension=24,
            depth=1,
            num_heads=2,
            num_frames=4 if is_clip else 1,
            tubelet_size=2,
            use_rope=use_rope,
        )
        self.projector = nn.ParameterList([param.detach().clone() for param in model.projector.parameters()])
        self.predictor = (RopeTransformerPredictor if use_rope else TransformerPredictor)(
            2,
            7 if sizes["projector"] == "mlp" else 24,
            36,
            depth=2,
            num_heads=3,
            num_time_steps=2 if is_clip else 1,
            num_mask_tokens=2 if is_clip else 1,
        )
        self.encoder.load_state_dict(model.context_encoder.state_dict())
        self.predictor.load_state_dict(model.predictor.state_dict())
        self.activation: nn.Module = {"relu": nn.ReLU(), "gelu": nn.GELU()}[sizes["projector_activation"]]

    def embed(self, x: torch.Tensor, visible: torch.Tensor | None = None) -> torch.Tensor:
        tokens = self.encoder(x, visible)
        if not len(self.projector):
            return tokens
        weight, bias, scale, shift, last_weight, last_bias = self.projector
        hidden = standardized((tokens @ weight.T + bias).flatten(0, 1), 0) * scale + shift
        return (self.activation(hidden) @ last_weight.T + last_bias).unflatten(0, tokens.shape[:2])


def reference_terms(
    trained: Reference, target: Reference, config: dict[str, Any], x: torch.Tensor, masks: Iterable[Any]
) -> dict[str, torch.Tensor]:
    """Returns the loss and its parts. target makes the targets: the EMA copy, or trained itself."""

    settings = config["loss"]
    with torch.set_grad_enabled(settings["target"] == "backprop"):
        whole = target.embed(x)
        wanted = standardized(whole, -1) if settings["target_normalization"] == "layer_norm" else whole
    contexts, errors = [], []
    for mask_index, (visible, blocks) in enumerate(masks):
        contexts.append(trained.embed(x, torch.tensor(visible)))
        differences = [
            trained.predictor(contexts[-1], Positions(torch.tensor(visible), torch.tensor(block), mask_index))
            - torch.stack([tokens[idx] for tokens, idx in zip(wanted, block, strict=True)])
            for block in blocks
        ]
        far = torch.stack(differences).abs()
        smooth = torch.where(far < 1, far.square() / 2, far - 0.5)
        errors.append((smooth if settings["prediction"] == "smooth_l1" else far).mean())
    prediction_loss = torch.stack(errors).mean()
    if settings["regularizer"] == "none":
        return {"loss": prediction_loss}

    seen = [*contexts, whole] if settings["regularizer_input"] == "context_and_target" else contexts
    pooled = [embeddings.mean(dim=1) for embeddings in seen]
    slices = settings["sigreg_num_slices"]
    penalties = [vicreg(x) if settings["regularizer"] == "vicreg" else sigreg(x, slices) for x in pooled]
    penalty = torch.stack(penalties).mean()
    return {"loss": prediction_loss + 0.3 * penalty, "prediction_loss": prediction_loss, "regularizer_loss": penalty}


@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.parametrize("name", ["ijepa", "vjepa", "vjepa2"])
def test_the_loss_and_its_gradients_are_those_of_the_reference(name: str, setting: str) -> None:
    model, config = build(name, SETTINGS[setting])
    target = Reference(model, config)
    trained_parts = (model.context_encoder, model.projector, model.predictor)
    with torch.no_grad():
        for part in trained_parts:
            for param in part.parameters():
                param.add_(0.1 * torch.randn_like(param))
    trained = Reference(model, config)
    model.update_target_encoder(MOMENTUM)
    if config["loss"]["target"] == "ema":
        with torch.no_grad():
            for old, new in zip(target.parameters(), trained.parameters(), strict=True):
                old.copy_(MOMENTUM * old + (1 - MOMENTUM) * new)
    else:
        target = trained
    masks = IMAGE_MASKS if name == "ijepa" else CLIP_MASKS
    x = torch.randn(4, 3, 8, 8) if name == "ijepa" else torch.randn(4, 3, 4, 8, 8)
    context_idxs = [torch.tensor(visible) for visible, _ in masks]
    blocks = [torch.tensor(block) for _, mask_blocks in masks for block in mask_blocks]

    terms = model(x, context_idxs[0] if name == "ijepa" else context_idxs, blocks, STEP)
    expected = reference_terms(trained, target, config, x, masks)

    assert terms.keys() == expected.keys()
    for key, value in expected.items():
        torch.testing.assert_close(terms[key], value, rtol=1e-4, atol=1e-6)
    terms["loss"].backward()
    expected["loss"].backward()
    params = [param for part in trained_parts for param in part.parameters()]
    for param, wanted in zip(params, trained.parameters(), strict=True):
        torch.testing.assert_close(param.grad, wanted.grad, rtol=1e-3, atol=1e-5)
