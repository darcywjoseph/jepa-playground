"""The parts a method is built from, each chosen by name in the config."""

import functools
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from jepa_playground import encoder, losses, predictor, regularizers, targets

Part = TypeVar("Part")

ENCODERS: dict[str, Callable[..., encoder.VisionTransformer]] = {
    "vit": encoder.VisionTransformer,
    "vit_rope": functools.partial(encoder.VisionTransformer, use_rope=True),
    "vit_cls": functools.partial(encoder.VisionTransformer, class_token=True),
    "vit_rope_cls": functools.partial(encoder.VisionTransformer, use_rope=True, class_token=True),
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


def check(config: dict[str, Any]) -> None:
    """Raises ValueError unless every part the config names is in its registry.

    A key the config does not have is skipped: V-JEPA 2-AC has no predictor, target or regulariser to choose.
    """

    for key, registry in REGISTRIES.items():
        section, name = key.split(".")
        if name in config.get(section, {}):
            lookup(registry, config[section][name], key)
