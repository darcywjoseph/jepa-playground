"""The loss and gradients of each setting of every method, beside the same computation written out."""

import math
from collections.abc import Iterable
from typing import Any

import pytest
import torch
from torch import nn

from jepa_playground.encoder import VisionTransformer
from jepa_playground.predictor import BlockCausalPredictor, Positions, RopeTransformerPredictor, TransformerPredictor
from jepa_playground.variants.ijepa import train as ijepa_train
from jepa_playground.variants.lejepa import train as lejepa_train
from jepa_playground.variants.lewm import train as lewm_train
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa2 import train as vjepa2_train
from jepa_playground.variants.vjepa2 import train_ac
from jepa_playground.variants.vjepa2.model_ac import ac_loss
from jepa_playground.views import Batch, Mask
from tests.conftest import IJEPA_CONFIG, assert_each_action_matters, randomise, shipped_config
from tests.test_train_smoke import AC_CONFIG, LEJEPA_CONFIG, LEWM_CONFIG, VJEPA2_CONFIG, VJEPA_CONFIG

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
    ([[1, 2, 6], [0, 3, 5], [2, 4, 7], [0, 5, 6]], [[[0], [7], [3], [4]], [[3], [1], [0], [2]]]),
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


def standardized(x: torch.Tensor, dim: int, eps: float = 1e-5) -> torch.Tensor:
    return (x - x.mean(dim, keepdim=True)) / (x.var(dim, correction=0, keepdim=True) + eps).sqrt()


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
        return {"loss": prediction_loss, "prediction_loss": prediction_loss}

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

    terms = model(x, [Mask(torch.tensor(visible), list(map(torch.tensor, blocks))) for visible, blocks in masks], STEP)
    expected = reference_terms(trained, target, config, x, masks)

    assert terms.keys() == expected.keys()
    for key, value in expected.items():
        torch.testing.assert_close(terms[key], value, rtol=1e-4, atol=1e-6)
    terms["loss"].backward()
    expected["loss"].backward()
    params = [param for part in trained_parts for param in part.parameters()]
    for param, wanted in zip(params, trained.parameters(), strict=True):
        torch.testing.assert_close(param.grad, wanted.grad, rtol=1e-3, atol=1e-5)


LEJEPA_SIZES = """model.image_size=8 model.patch_size=4 model.embedding_dimension=24 model.depth=2 model.num_heads=2
    model.linear_head_dimension=11 model.projector_hidden=[9,8] model.projector_dimension=7 model.drop_path=0.4
    views.num_views=3 loss.regularizer_weight=0.3""".split()
LEJEPA_SETTINGS = {
    "shipped": ["loss.sigreg_num_slices=5"],
    "mean": ["model.pool=mean", "loss.sigreg_num_slices=5"],
    "fixed-positions": ["model.learned_positions=false", "loss.regularizer=none"],
    "vicreg-stopgrad": ["loss.regularizer=vicreg", "loss.target=stopgrad", "loss.prediction=l1"],
    "backprop": ["loss.regularizer=vicreg", "loss.prediction=l1"],
    "normalized": ["loss.regularizer=vicreg", "loss.target_normalization=layer_norm", "loss.prediction=smooth_l1"],
    "gelu": ["loss.sigreg_num_slices=5", "model.projector_activation=gelu"],
    "no-projector": ["loss.sigreg_num_slices=5", "model.projector=none", "model.pool=mean"],
}


class LeJEPAReference(nn.Module):
    """The weights of a LeJEPA: an encoder, a linear head and those of a projector's layers, if it has one."""

    def __init__(self, model: Any, sizes: dict[str, Any]) -> None:
        super().__init__()
        self.has_class_token = sizes["pool"] == "class_token"
        self.encoder = VisionTransformer(
            8,
            4,
            embedding_dimension=24,
            depth=2,
            num_heads=2,
            class_token=self.has_class_token,
            learned_positions=sizes["learned_positions"],
            drop_path=0.4,
        )
        self.encoder.load_state_dict(model.encoder.state_dict())
        self.weights = nn.ParameterList(
            [param.detach().clone() for part in (model.head, model.projector) for param in part.parameters()]
        )
        self.activation: nn.Module = {"relu": nn.ReLU(), "gelu": nn.GELU()}[sizes["projector_activation"]]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns the projection of each view, [B * V, P]."""

        tokens = self.encoder(x)
        pooled = tokens[:, 0] if self.has_class_token else tokens.sum(dim=1) / tokens.size(1)
        head_weight, head_bias, *layers = self.weights
        z = pooled @ head_weight.T + head_bias
        while layers:
            weight, bias, *layers = layers
            z = z @ weight.T + bias
            if layers:
                scale, shift, *layers = layers
                z = self.activation(standardized(z, 0) * scale + shift)
        return z


def lejepa_reference_terms(reference: nn.Module, config: dict[str, Any], x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Returns the loss and its parts: the mean, over views and images, of the error of a view to its image's centre."""

    settings, num_views = config["loss"], config["views"]["num_views"]
    z = reference(x)
    images = [z[start : start + num_views] for start in range(0, len(z), num_views)]
    errors = []
    for of_image in images:
        centre = of_image.sum(dim=0) / num_views
        if settings["target"] == "stopgrad":
            centre = centre.detach()
        if settings["target_normalization"] == "layer_norm":
            centre = standardized(centre, 0)
        far = (of_image - centre).abs()
        smooth = torch.where(far < 1, far.square() / 2, far - 0.5)
        errors.append({"mse": far.square(), "l1": far, "smooth_l1": smooth}[settings["prediction"]])
    prediction_loss = torch.stack(errors).mean()
    if settings["regularizer"] == "none":
        return {"loss": prediction_loss, "prediction_loss": prediction_loss}

    by_view = [torch.stack([of_image[view] for of_image in images]) for view in range(num_views)]
    slices = settings["sigreg_num_slices"]
    penalties = [
        vicreg(of_view) if settings["regularizer"] == "vicreg" else sigreg(of_view, slices) for of_view in by_view
    ]
    penalty = sum(penalties, torch.tensor(0.0)) / num_views
    return {"loss": prediction_loss + 0.3 * penalty, "prediction_loss": prediction_loss, "regularizer_loss": penalty}


@pytest.mark.parametrize("setting", LEJEPA_SETTINGS)
def test_the_loss_of_lejepa_and_its_gradients_are_those_of_the_reference(setting: str) -> None:
    config = shipped_config(LEJEPA_CONFIG, [*LEJEPA_SIZES, *LEJEPA_SETTINGS[setting]])
    torch.manual_seed(0)
    model = lejepa_train.build_model(config)
    with torch.no_grad():
        for param in model.parameters():
            param.add_(0.1 * torch.randn_like(param))
    reference = LeJEPAReference(model, config["model"])
    x = torch.randn(5 * 3, 3, 8, 8)

    # the same seed drops the same residual branches.
    torch.manual_seed(1)
    terms = model(x, STEP)
    torch.manual_seed(1)
    expected = lejepa_reference_terms(reference, config, x)

    assert terms.keys() == expected.keys()
    for key, value in expected.items():
        torch.testing.assert_close(terms[key], value, rtol=1e-4, atol=1e-6)
    terms["loss"].backward()
    expected["loss"].backward()
    for param, wanted in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(param.grad, wanted.grad, rtol=1e-3, atol=1e-5)


LEWM_SIZES = """data.frameskip=3 data.batch_size=5 model.image_size=8 model.patch_size=4 model.embedding_dimension=24
    model.depth=2 model.num_heads=2 model.projector_hidden=[9] model.projector_dimension=7 model.predictor_depth=2
    model.predictor_num_heads=3 model.predictor_head_dimension=5 model.predictor_mlp_dimension=11
    model.predictor_dropout=0.0 model.predictor_output_hidden=13 loss.regularizer_weight=0.3""".split()
NO_LEWM_PROJECTOR = [each for each in LEWM_SIZES if not each.startswith("model.projector_")] + ["model.projector=none"]
FEW_SLICES = "loss.sigreg_num_slices=5"
LEWM_SETTINGS = {
    "shipped": [*LEWM_SIZES, FEW_SLICES],
    "two-frames": [*LEWM_SIZES, FEW_SLICES, "views.num_frames=2"],
    "context": [*LEWM_SIZES, FEW_SLICES, "loss.regularizer_input=context"],
    "stopgrad": [*LEWM_SIZES, "loss.regularizer=vicreg", "loss.target=stopgrad", "loss.prediction=l1"],
    "normalized": [
        *(*LEWM_SIZES, "loss.regularizer=vicreg", "loss.regularizer_input=context"),
        *("loss.target_normalization=layer_norm", "loss.prediction=smooth_l1", "model.projector_activation=relu"),
    ],
    "unregularized": [*LEWM_SIZES[:-1], "loss.regularizer=none", "views.num_frames=6"],
    "no-projector": [*NO_LEWM_PROJECTOR, FEW_SLICES, "model.pool=mean"],
    "no-predictor": [*(each for each in LEWM_SIZES if "predictor_" not in each), FEW_SLICES, "model.predictor=none"],
}


class LeWMReference(nn.Module):
    """LeWM as its paper describes it, frame by frame, with a copy of a model's weights. Dropout is left out."""

    def __init__(self, model: Any, config: dict[str, Any]) -> None:
        super().__init__()
        self.sizes = sizes = config["model"]
        self.encoder = VisionTransformer(
            8,
            4,
            embedding_dimension=24,
            depth=2,
            num_heads=2,
            class_token=sizes["pool"] == "class_token",
            learned_positions=True,
            norm_eps=1e-12,
        )
        self.encoder.load_state_dict(model.encoder.state_dict())
        rest = {name: param for name, param in model.named_parameters() if not name.startswith("encoder.")}
        self.weights = {name: param.detach().clone().requires_grad_() for name, param in rest.items()}
        self.mean, self.std = model.action_mean.clone(), model.action_std.clone()

    def linear(self, name: str, x: torch.Tensor) -> torch.Tensor:
        out = x @ self.weights[f"{name}.weight"].T
        return out + self.weights[f"{name}.bias"] if f"{name}.bias" in self.weights else out

    def norm(self, name: str, x: torch.Tensor, dim: int) -> torch.Tensor:
        """Layer norm over the last dimension or batch norm over the first, with the learned scale and shift."""

        return standardized(x, dim) * self.weights[f"{name}.weight"] + self.weights[f"{name}.bias"]

    def mlp(self, name: str, x: torch.Tensor, activation: nn.Module) -> torch.Tensor:
        """An MLP of one hidden layer with batch norm over every row of x [n, D]."""

        return self.linear(f"{name}.4", activation(self.norm(f"{name}.1", self.linear(f"{name}.0", x), 0)))

    def embed(self, frames: torch.Tensor) -> torch.Tensor:
        """frames [n, 3, 8, 8] -> latents [n, P]."""

        tokens = self.encoder(frames)
        pooled = tokens[:, 0] if self.sizes["pool"] == "class_token" else tokens.sum(dim=1) / tokens.size(1)
        if self.sizes["projector"] == "none":
            return pooled
        return self.mlp(
            "projector.mlp", pooled, {"relu": nn.ReLU(), "gelu": nn.GELU()}[self.sizes["projector_activation"]]
        )

    def attend(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """x [B, T, P] -> [B, T, P]: each frame takes the values of itself and of the frames before it."""

        x = self.norm(f"{name}.norm", x, -1)
        queries, keys, values = self.linear(f"{name}.to_qkv", x).unflatten(-1, (3, 3, 5)).unbind(dim=2)  # [B, T, 3, 5]
        out = []
        for frame in range(x.size(1)):
            seen = range(frame + 1)
            likeness = [(queries[:, frame] * keys[:, earlier]).sum(-1) / math.sqrt(5) for earlier in seen]
            weights = torch.stack(likeness).exp()
            weights = weights / weights.sum(dim=0)
            out.append(sum(weights[earlier][..., None] * values[:, earlier] for earlier in seen))
        return self.linear(f"{name}.to_out.0", torch.stack(out, dim=1).flatten(2))

    def predict(self, latents: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """latents [B, T, P] and the action taken at each -> the guess for the latent after each, [B, T, P]."""

        if self.sizes["predictor"] == "none":
            return latents
        c, silu = (actions - self.mean) / self.std, nn.SiLU()
        c = self.linear("predictor.conditioning_encoder.1", self.linear("predictor.conditioning_encoder.0", c))
        c = self.linear("predictor.conditioning_encoder.3", silu(c))
        x = latents + self.weights["predictor.transformer.pos_embedding"][:, : latents.size(1)]
        for index in range(2):
            layer = f"predictor.transformer.layers.{index}"
            shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = self.linear(
                f"{layer}.adaLN_modulation.1", silu(c)
            ).chunk(6, dim=-1)
            x = x + gate * self.attend(f"{layer}.attn", standardized(x, -1, 1e-6) * (1 + scale) + shift)
            hidden = self.norm(f"{layer}.mlp.0", standardized(x, -1, 1e-6) * (1 + mlp_scale) + mlp_shift, -1)
            x = x + mlp_gate * self.linear(f"{layer}.mlp.4", nn.functional.gelu(self.linear(f"{layer}.mlp.1", hidden)))
        x = self.norm("predictor.transformer.norm", x, -1)
        return self.mlp("predictor.output_projection.mlp", x.flatten(0, 1), nn.GELU()).unflatten(0, x.shape[:2])


def lewm_reference_terms(
    reference: LeWMReference, config: dict[str, Any], frames: torch.Tensor, actions: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Returns the loss and its parts of windows [B, T, 3, 8, 8] and the action between each two frames."""

    settings, num_frames = config["loss"], config["views"]["num_frames"]
    z = reference.embed(frames.flatten(0, 1)).unflatten(0, frames.shape[:2])
    guesses = reference.predict(z[:, : num_frames - 1], actions)
    errors = []
    for frame in range(num_frames - 1):
        wanted = z[:, frame + 1].detach() if settings["target"] == "stopgrad" else z[:, frame + 1]
        if settings["target_normalization"] == "layer_norm":
            wanted = standardized(wanted, -1)
        far = (guesses[:, frame] - wanted).abs()
        smooth = torch.where(far < 1, far.square() / 2, far - 0.5)
        errors.append({"mse": far.square(), "l1": far, "smooth_l1": smooth}[settings["prediction"]])
    prediction_loss = torch.stack(errors).mean()
    if settings["regularizer"] == "none":
        return {"loss": prediction_loss, "prediction_loss": prediction_loss}

    penalised = range(num_frames if settings["regularizer_input"] == "context_and_target" else num_frames - 1)
    slices = settings["sigreg_num_slices"]
    penalty = torch.stack(
        [vicreg(z[:, at]) if settings["regularizer"] == "vicreg" else sigreg(z[:, at], slices) for at in penalised]
    ).mean()
    return {"loss": prediction_loss + 0.3 * penalty, "prediction_loss": prediction_loss, "regularizer_loss": penalty}


@pytest.mark.parametrize("setting", LEWM_SETTINGS)
def test_the_loss_of_lewm_and_its_gradients_are_those_of_the_reference(setting: str) -> None:
    config = shipped_config(LEWM_CONFIG, LEWM_SETTINGS[setting])
    torch.manual_seed(0)
    model = lewm_train.build_model(config)
    with torch.no_grad():
        for param in model.parameters():
            param.add_(0.1 * torch.randn_like(param))
    model.action_mean.copy_(torch.linspace(-1, 1, 6))
    model.action_std.copy_(torch.linspace(0.5, 2, 6))
    reference = LeWMReference(model, config)
    num_frames = config["views"]["num_frames"]
    frames, actions = torch.randn(5, num_frames, 3, 8, 8), 3 * torch.randn(5, num_frames - 1, 6)
    if config["model"]["predictor"] != "none" and num_frames > 2:
        latents = model.encode(frames)[:, :-1]
        assert_each_action_matters(lambda taken: model.predict(latents, taken), actions)

    terms = model(frames, actions, STEP)
    expected = lewm_reference_terms(reference, config, frames, actions)

    assert terms.keys() == expected.keys()
    for key, value in expected.items():
        torch.testing.assert_close(terms[key], value, rtol=1e-4, atol=1e-6)
    terms["loss"].backward()
    expected["loss"].backward()
    wanted = {f"encoder.{name}": param.grad for name, param in reference.encoder.named_parameters()}
    wanted |= {name: param.grad for name, param in reference.weights.items()}
    assert wanted.keys() == dict(model.named_parameters()).keys()
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, wanted[name], rtol=1e-3, atol=1e-5)


AC_SIZES = """encoder_checkpoint=null views.num_frames=5 model.image_size=8 model.patch_size=4
    model.embedding_dimension=24 model.depth=1 model.num_heads=2 model.predictor_dimension=36 model.predictor_depth=2
    model.predictor_num_heads=3""".split()
AC_SETTINGS = {
    "shipped": [],
    "one-step": ["loss.rollout_steps=1", "loss.prediction=mse"],
    "every-step": ["loss.rollout_steps=4", "loss.prediction=smooth_l1", "model.tubelet_size=1"],
}


def ac_reference_terms(
    encoder: nn.Module,
    predictor: nn.Module,
    config: dict[str, Any],
    frames: torch.Tensor,
    actions: torch.Tensor,
    states: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Returns the loss and its two terms of episodes [B, T, 3, 8, 8], one guess at a time.

    A guess is made from the frames up to one and from the action and state of each, and never sees a later row.
    """

    tubelet, last = config["model"]["tubelet_size"], frames.size(1) - 1

    def embed(frame: torch.Tensor) -> torch.Tensor:
        return standardized(encoder(torch.stack([frame] * tubelet, dim=2) if tubelet > 1 else frame), -1)

    def guess(seen: list[torch.Tensor]) -> torch.Tensor:
        known = [torch.cat([actions[:, frame], states[:, frame]], dim=1) for frame in range(len(seen))]
        predicted = predictor(torch.stack(seen, dim=1), conditioning=torch.stack(known, dim=1))
        return standardized(predicted[:, -1], -1)

    def error(guessed: torch.Tensor, frame: int) -> torch.Tensor:
        far = (guessed - true[frame]).abs()
        smooth = torch.where(far < 1, far.square() / 2, far - 0.5)
        return {"mse": far.square(), "l1": far, "smooth_l1": smooth}[config["loss"]["prediction"]].mean()

    with torch.no_grad():
        true = [embed(frame) for frame in frames.unbind(dim=1)]
    teacher = torch.stack([error(guess(true[:frame]), frame) for frame in range(1, last + 1)]).mean()
    imagined = true[:1]
    for _ in range(config["loss"]["rollout_steps"]):
        imagined.append(guess(imagined))
    rollout = torch.stack([error(guessed, frame) for frame, guessed in enumerate(imagined) if frame]).mean()
    return {"loss": teacher + rollout, "teacher_loss": teacher, "rollout_loss": rollout}


@pytest.mark.parametrize("setting", AC_SETTINGS)
def test_the_loss_of_the_action_conditioned_vjepa2_and_its_gradients_are_those_of_the_reference(setting: str) -> None:
    config = shipped_config(AC_CONFIG, [*AC_SIZES, *AC_SETTINGS[setting]])
    torch.manual_seed(0)
    model = train_ac.build(config, torch.device("cpu"))[0]
    randomise(model)
    tubelet = config["model"]["tubelet_size"]
    encoder = VisionTransformer(
        *(8, 4), embedding_dimension=24, depth=1, num_heads=2, num_frames=tubelet, tubelet_size=tubelet, use_rope=True
    )
    encoder.load_state_dict(model.encoder.state_dict())
    predictor = BlockCausalPredictor(2, 24, 36, depth=2, num_heads=3, action_dimension=2, state_dimension=2)
    predictor.load_state_dict(model.predictor.state_dict())
    frames, actions, states = torch.randn(3, 5, 3, 8, 8), torch.randn(3, 4, 2), torch.randn(3, 5, 2)
    tokens = model.encode(frames)[:, :-1]
    predict = model.representations
    assert_each_action_matters(lambda taken: predict(tokens, taken, states[:, :-1])["prediction_"], actions)
    assert_each_action_matters(lambda held: predict(tokens, actions, held)["prediction_"], states[:, :-1])

    batch = Batch(frames, None, [], torch.cat([actions, states[:, :-1]], dim=-1))
    terms = train_ac.training_step(model, batch, STEP)
    expected = ac_reference_terms(encoder, predictor, config, frames, actions, states)

    assert terms.keys() == expected.keys()
    for key, value in expected.items():
        torch.testing.assert_close(terms[key], value, rtol=1e-4, atol=1e-6)
    terms["loss"].backward()
    expected["loss"].backward()
    for param, wanted in zip(model.predictor.parameters(), predictor.parameters(), strict=True):
        torch.testing.assert_close(param.grad, wanted.grad, rtol=1e-3, atol=1e-5)
    assert all(param.grad is None and not param.requires_grad for param in model.encoder.parameters())


@pytest.mark.parametrize(("steps", "rolled"), [(1, 4 / 3), (2, 6 / 6), (3, 8 / 9)])
def test_the_two_terms_of_the_action_conditioned_vjepa2_worked_out_by_hand(steps: int, rolled: float) -> None:
    def predictor(context: torch.Tensor, positions: Positions | None, conditioning: torch.Tensor) -> torch.Tensor:
        action, state = conditioning[:, :, None, :1], conditioning[:, :, None, 1:]
        return context + r * (action * torch.tensor([1.0, 1, -2]) + state * torch.tensor([1.0, -2, 1]))

    # one episode of four frames of one token. Layer norm keeps each, as its mean is 0 and its spread 1.
    r = math.sqrt(1.5)
    frames = r * torch.tensor([[-1.0, 0, 1], [1, -1, 0], [1, 0, -1], [-1, 0, 1]]).view(1, 4, 1, 3)
    actions, states = torch.tensor([[[1.0], [0], [-1]]]), torch.tensor([[[0.0], [1], [0], [9]]])

    teacher, rollout = ac_loss(predictor, frames, actions, states, steps)

    # in units of r, and summed over the three numbers. From the true frames the guesses are (0, 1, -1), 4 off,
    # (2, -3, 1) / sqrt(7), 2 + 2 / sqrt(7) off, and (0, -1, 1), 2 off.
    assert teacher.item() == pytest.approx(r * (4 + 2 + 2 / math.sqrt(7) + 2) / 9, abs=1e-4)
    # fed back, they are (0, 1, -1), then (1, -1, 0), 2 off, then (0, -2, 2), which layer norm halves, 2 off.
    assert rollout.item() == pytest.approx(r * rolled, abs=1e-4)
