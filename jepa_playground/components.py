"""The parts a method is built from, each chosen by name in the config."""

import functools
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from jepa_playground import encoder, losses, predictor, regularizers, targets

Part = TypeVar("Part")

ENCODERS: dict[str, Callable[..., encoder.VisionTransformer]] = {
    "vit": encoder.VisionTransformer,
    "vit_rope": functools.partial(encoder.VisionTransformer, use_rope=True),
}
PREDICTORS: dict[str, Callable[..., predictor.Predictor]] = {
    "transformer": predictor.Predictor,
    "transformer_rope": functools.partial(predictor.Predictor, use_rope=True),
}
PREDICTION_LOSSES = {"smooth_l1": losses.smooth_l1, "l1": losses.l1, "mse": losses.mse}
REGULARIZERS = {"none": None, "sigreg": regularizers.sigreg, "vicreg": regularizers.vicreg}

# map config key to the registry its value is looked up in.
REGISTRIES: dict[str, Mapping[str, Any]] = {
    "model.encoder": ENCODERS,
    "model.predictor": PREDICTORS,
    "loss.prediction": PREDICTION_LOSSES,
    "loss.target": targets.TARGETS,
    "loss.regularizer": REGULARIZERS,
}
USED_ONLY_BY: dict[str, tuple[str, tuple[str, ...]]] = {
    "optimization.ema": ("loss.target", ("ema",)),
    "loss.regularizer_weight": ("loss.regularizer", ("sigreg", "vicreg")),
    "loss.sigreg_projections": ("loss.regularizer", ("sigreg",)),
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


def check(config: dict[str, Any], overrides: Sequence[str] = ()) -> None:
    """Raises ValueError unless every part the config names is in its registry, model.num_heads divides the model's
    dimensions and every override is used.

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
    for name in ("embedding_dimension", "predictor_dimension"):
        if name in model and "num_heads" in model and model[name] % model["num_heads"]:
            raise ValueError(
                f"model.num_heads is {model['num_heads']}, which does not divide model.{name}, {model[name]}."
            )
    for override in overrides:
        key = override.split("=", 1)[0]
        if key not in USED_ONLY_BY:
            continue
        chooser, choices = USED_ONLY_BY[key]
        section, name = chooser.split(".")
        chosen = config.get(section, {}).get(name)
        if chosen is not None and chosen not in choices:
            raise ValueError(f"{key} is only used when {chooser} is {' or '.join(choices)}, and it is {chosen!r}.")
