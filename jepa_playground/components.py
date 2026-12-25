"""The parts a method is built from, each chosen by name in the config."""

import functools
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

import torch
from torch import nn

from jepa_playground import encoder, losses, predictor, projector, regularizers, targets

Part = TypeVar("Part")

ENCODERS: dict[str, Callable[..., encoder.VisionTransformer]] = {
    "vit": encoder.VisionTransformer,
    "vit_rope": functools.partial(encoder.VisionTransformer, use_rope=True),
}
PROJECTORS: dict[str, Callable[..., nn.Module]] = {"none": nn.Identity, "mlp": projector.MLPProjector}
ACTIVATIONS: dict[str, type[nn.Module]] = {"relu": nn.ReLU, "gelu": nn.GELU}
PREDICTORS: dict[str, Callable[..., predictor.Predictor]] = {
    "transformer": predictor.Predictor,
    "transformer_rope": functools.partial(predictor.Predictor, use_rope=True),
}
PREDICTION_LOSSES = {"smooth_l1": losses.smooth_l1, "l1": losses.l1, "mse": losses.mse}
REGULARIZERS = {"none": None, "sigreg": regularizers.sigreg, "vicreg": regularizers.vicreg}
# whether the regulariser also sees the target's embeddings.
REGULARIZER_INPUTS = {"context": False, "context_and_target": True}

# map config key to the registry its value is looked up in.
REGISTRIES: dict[str, Mapping[str, Any]] = {
    "model.encoder": ENCODERS,
    "model.projector": PROJECTORS,
    "model.projector_activation": ACTIVATIONS,
    "model.predictor": PREDICTORS,
    "loss.prediction": PREDICTION_LOSSES,
    "loss.target": targets.TARGETS,
    "loss.target_normalization": targets.TARGET_NORMALIZATIONS,
    "loss.regularizer": REGULARIZERS,
    "loss.regularizer_input": REGULARIZER_INPUTS,
}
USED_ONLY_BY: dict[str, tuple[str, tuple[str, ...]]] = {
    "model.projector_hidden": ("model.projector", ("mlp",)),
    "model.projector_activation": ("model.projector", ("mlp",)),
    "model.projector_dimension": ("model.projector", ("mlp",)),
    "optimization.ema": ("loss.target", ("ema",)),
    "loss.regularizer_input": ("loss.regularizer", ("sigreg", "vicreg")),
    "loss.regularizer_weight": ("loss.regularizer", ("sigreg", "vicreg")),
    "loss.sigreg_num_slices": ("loss.regularizer", ("sigreg",)),
}


def lookup(registry: Mapping[str, Part], name: str, key: str) -> Part:
    """Returns the part called name.

    Args:
        key: the config key that holds name, for the error.

    Raises:
        ValueError: if name is not in registry.
    """

    if name not in registry:
        raise ValueError(f"{key} is {name!r}; use one of: {', '.join(registry)}.")
    return registry[name]


def build_encoder(model_config: dict[str, Any], **options: Any) -> encoder.VisionTransformer:
    """Returns the encoder model.encoder names, with the size the model section gives it.

    Args:
        model_config: the config's model section.
        options: what the method decides for itself, such as rescale, as arguments of the encoder's constructor.
    """

    return lookup(ENCODERS, model_config["encoder"], "model.encoder")(
        image_size=model_config["image_size"],
        patch_size=model_config["patch_size"],
        embedding_dimension=model_config["embedding_dimension"],
        depth=model_config["depth"],
        num_heads=model_config["num_heads"],
        **options,
    )


def build_projector(model_config: dict[str, Any]) -> nn.Module:
    """Returns the projector model.projector names, which for none gives back what it is given."""

    return lookup(PROJECTORS, model_config["projector"], "model.projector")(
        model_config["embedding_dimension"],
        hidden=model_config["projector_hidden"],
        activation=lookup(ACTIVATIONS, model_config["projector_activation"], "model.projector_activation"),
        dimension=model_config["projector_dimension"],
    )


def build_predictor(
    model_config: dict[str, Any], vit: encoder.VisionTransformer, **options: Any
) -> predictor.Predictor:
    """Returns the predictor model.predictor names, for the patch grid of the encoder and the width of the projector.

    Args:
        model_config: the config's model section.
        vit: the encoder.
        options: what the method decides for itself, such as zero_init_mask_tokens, as arguments of the
            predictor's constructor.
    """

    projects = model_config.get("projector", "none") != "none"
    return lookup(PREDICTORS, model_config["predictor"], "model.predictor")(
        vit.grid_size,
        embedding_dimension=model_config["projector_dimension" if projects else "embedding_dimension"],
        predictor_dimension=model_config["predictor_dimension"],
        depth=model_config["predictor_depth"],
        num_heads=model_config["predictor_num_heads"],
        num_time_steps=vit.num_time_steps,
        **options,
    )


def build_regularizer(loss_config: dict[str, Any]) -> Callable[[torch.Tensor, int], torch.Tensor] | None:
    """Returns the regulariser loss.regularizer names, SIGReg with the config's number of slices, or None for none."""

    regularizer = lookup(REGULARIZERS, loss_config["regularizer"], "loss.regularizer")
    if regularizer is regularizers.sigreg:
        return functools.partial(regularizers.sigreg, num_slices=loss_config["sigreg_num_slices"])
    return regularizer


def build_loss(loss_config: dict[str, Any]) -> dict[str, Any]:
    """Returns the parts the config's loss section names, as arguments of the JEPA constructor."""

    return {
        "prediction_loss": lookup(PREDICTION_LOSSES, loss_config["prediction"], "loss.prediction"),
        "target": lookup(targets.TARGETS, loss_config["target"], "loss.target"),
        "regularizer": build_regularizer(loss_config),
        "regularizer_weight": loss_config["regularizer_weight"],
        "target_normalization": lookup(
            targets.TARGET_NORMALIZATIONS, loss_config["target_normalization"], "loss.target_normalization"
        ),
        "regularize_target": lookup(REGULARIZER_INPUTS, loss_config["regularizer_input"], "loss.regularizer_input"),
    }


def check_regularizer_input(loss_config: dict[str, Any]) -> None:
    """Raises ValueError for a regulariser on targets that get no gradient."""

    sees_target = loss_config["regularizer"] != "none" and loss_config["regularizer_input"] == "context_and_target"
    if sees_target and loss_config["target"] != "backprop":
        raise ValueError(
            "loss.regularizer_input is 'context_and_target', which needs loss.target=backprop: with "
            f"{loss_config['target']!r} no gradient reaches the target's embeddings."
        )


def check_num_frames(key: str, num_frames: int, tubelet_size: int) -> None:
    """Raises ValueError unless tubelets fill a clip of the num_frames that config key gives, or it is one image."""

    if num_frames > 1 and num_frames % tubelet_size:
        raise ValueError(f"{key} is {num_frames}, not a multiple of model.tubelet_size, {tubelet_size}.")


def check(config: dict[str, Any], overrides: Sequence[str] = ()) -> None:
    """Raises ValueError unless every part the config names is in its registry, the heads of the encoder and of the
    predictor divide their widths, patches fill the input and every override is used.

    A key the config does not have is skipped: V-JEPA 2-AC has no predictor, target or regulariser to choose.

    Args:
        overrides: the section.key=value settings given on the command line. One that only a part the config
            did not choose uses would change nothing, so it is refused.
    """

    for key, registry in REGISTRIES.items():
        section, name = key.split(".")
        if name in config.get(section, {}):
            lookup(registry, config[section][name], key)
    model = config.get("model", {})
    for heads, name in (("num_heads", "embedding_dimension"), ("predictor_num_heads", "predictor_dimension")):
        if heads in model and name in model and model[name] % model[heads]:
            raise ValueError(f"model.{heads} is {model[heads]}, which does not divide model.{name}, {model[name]}.")
    if "image_size" in model and model["image_size"] % model["patch_size"]:
        raise ValueError(
            f"model.image_size is {model['image_size']}, not a multiple of model.patch_size, {model['patch_size']}."
        )
    if "num_frames" in model:
        check_num_frames("model.num_frames", model["num_frames"], model["tubelet_size"])
    for override in overrides:
        key = override.split("=", 1)[0]
        if key not in USED_ONLY_BY:
            continue
        chooser, choices = USED_ONLY_BY[key]
        section, name = chooser.split(".")
        chosen = config.get(section, {}).get(name)
        if chosen is not None and chosen not in choices:
            raise ValueError(f"{key} is only used when {chooser} is {' or '.join(choices)}, and it is {chosen!r}.")
        if key == "model.projector_activation" and not model["projector_hidden"]:
            raise ValueError(f"{key} is only used between layers, and model.projector_hidden is [], which leaves one.")
