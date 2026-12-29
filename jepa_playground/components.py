"""The parts a method is built from, each chosen by name in the config."""

import contextlib
import functools
import inspect
import logging
import re
import types
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, TypeVar, cast

import torch
import yaml
from torch import nn

from jepa_playground import encoder, losses, predictor, projector, regularizers, targets, views
from jepa_playground.config import import_outside, shipped_configs

logger = logging.getLogger(__name__)

Part = TypeVar("Part")

ENCODERS: dict[str, Callable[..., encoder.VisionTransformer]] = {
    "vit": encoder.VisionTransformer,
    "vit_rope": encoder.rope_vision_transformer,
}
POOLS = {"class_token": encoder.CLASS_TOKEN, "mean": encoder.MEAN}
PROJECTORS: dict[str, Callable[..., nn.Module]] = {"none": projector.NoProjector, "mlp": projector.MLPProjector}
ACTIVATIONS: dict[str, type[nn.Module]] = {"relu": nn.ReLU, "gelu": nn.GELU}
PREDICTORS: dict[str, type[predictor.Predictor]] = {
    "none": predictor.NoPredictor,
    "transformer": predictor.TransformerPredictor,
    "transformer_rope": predictor.RopeTransformerPredictor,
    "causal_adaln": predictor.CausalAdaLNPredictor,
    "block_causal": predictor.BlockCausalPredictor,
}
# what a predictor's constructor may ask for that no predictor_ setting gives: `build_predictor` or the method does.
PREDICTOR_SIZES = {
    "grid_size",
    "num_time_steps",
    "num_mask_tokens",
    "zero_init_mask_tokens",
    "history_size",
    "embedding_dimension",
    "action_dimension",
    "state_dimension",
    "conditioning_dimension",
}
# what a view maker's constructor may ask for that no views setting gives.
VIEW_SIZES = {"grid_size", "num_time_steps", "conditioning_columns"}
PREDICTION_LOSSES = {"smooth_l1": losses.smooth_l1, "l1": losses.l1, "mse": losses.mse}
REGULARIZERS = {"none": None, "sigreg": regularizers.sigreg, "vicreg": regularizers.vicreg}
REGULARIZER_INPUTS = {"context": regularizers.CONTEXT, "context_and_target": regularizers.CONTEXT_AND_TARGET}

# map config key to the registry its value is looked up in.
REGISTRIES: dict[str, Mapping[str, Any]] = {
    "views.type": views.VIEWS,
    "model.encoder": ENCODERS,
    "model.pool": POOLS,
    "model.projector": PROJECTORS,
    "model.projector_activation": ACTIVATIONS,
    "model.predictor": PREDICTORS,
    "loss.prediction": PREDICTION_LOSSES,
    "loss.target": targets.TARGETS,
    "loss.target_normalization": targets.TARGET_NORMALIZATIONS,
    "loss.regularizer": REGULARIZERS,
    "loss.regularizer_input": REGULARIZER_INPUTS,
}
# the keys of REGISTRIES that also take a class from outside the package, as module.Class.
TAKES_OUTSIDE = {"views.type"}
# map config key to the key that picks a part and a test of which parts use the setting. `OWN_ARGUMENTS` gives the
# settings of one part alone.
USED_ONLY_BY: dict[str, tuple[str, Callable[[Any], bool]]] = {
    "model.projector_hidden": ("model.projector", lambda part: part is not projector.NoProjector),
    "model.projector_activation": ("model.projector", lambda part: part is not projector.NoProjector),
    "model.projector_dimension": ("model.projector", lambda part: part is not projector.NoProjector),
    "optimization.ema": ("loss.target", lambda target: target.copies),
    "loss.regularizer_input": ("loss.regularizer", lambda part: part is not None),
    "loss.regularizer_weight": ("loss.regularizer", lambda part: part is not None),
}


class NeedsSetting(ValueError):
    """The refusal of a setting that works once another one changes.

    Attributes:
        key: the config key of the other setting.
        choices: the values of it that will do.
    """

    def __init__(self, message: str, key: str, choices: Sequence[Any]) -> None:
        super().__init__(message)
        self.key = key
        self.choices = choices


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
    """Returns the encoder model.encoder names, with the size and any other argument the model section gives it.

    Args:
        model_config: the config's model section.
        options: what the method decides for itself, such as rescale, as arguments of the encoder's constructor.
    """

    part = lookup(ENCODERS, model_config["encoder"], "model.encoder")
    sizes = ("image_size", "patch_size", "embedding_dimension", "depth", "num_heads")
    given = {name: model_config[name] for name in sizes}
    given |= {name: model_config[name] for name in constructor_arguments(part) if name in model_config}
    return part(**{**given, **options})


def build_projector(model_config: dict[str, Any]) -> nn.Module:
    """Returns the projector model.projector names, which for none gives back what it is given."""

    name = model_config["projector"]
    part = lookup(PROJECTORS, name, "model.projector")
    settings = {f"model.{key}": value for key, value in model_config.items()}
    given = {argument.name: settings[key] for key, argument in projector_arguments(name).items() if key in settings}
    return part(
        model_config["embedding_dimension"],
        hidden=model_config["projector_hidden"],
        activation=lookup(ACTIVATIONS, model_config["projector_activation"], "model.projector_activation"),
        dimension=model_config["projector_dimension"],
        **given,
    )


def check_projector(name: str) -> None:
    """Raises ValueError unless the projector called name can be given what `build_projector` gives it."""

    own = {argument.name: None for argument in projector_arguments(name).values()}
    try:
        inspect.signature(PROJECTORS[name]).bind(None, hidden=None, activation=None, dimension=None, **own)
    except TypeError as error:
        raise ValueError(
            f"model.projector is {name!r}, which must take the width of the embeddings, then hidden, activation and "
            f"dimension by name: {error}."
        ) from None


def view_maker(name: str) -> type[views.ViewMaker]:
    """Returns the class views.type names: a shipped one by its name in `VIEWS`, or another as module.Class.

    Raises:
        ValueError: if there is no such class, or it is not a view maker.
    """

    if name in views.VIEWS:
        return views.VIEWS[name]
    hint = (
        f"Set it to one of: {', '.join(views.VIEWS)}, or to a class of your own, as module.Class from the directory "
        "you run in."
    )
    module, _, class_name = str(name).rpartition(".")
    if not module:
        raise ValueError(f"views.type is {name!r}, which is not known. {hint}")
    part = getattr(import_outside(module, "views.type", name, hint), class_name, None)
    if not isinstance(part, type):
        raise ValueError(f"views.type is {name!r}, and {module} has no class {class_name!r}. {hint}")
    if not (hasattr(part, "provides") and hasattr(part, "wrap")):
        raise ValueError(
            f"views.type is {name!r}, which is not a view maker. Make it a subclass of "
            "jepa_playground.views.MaskedViews, of AugmentedViews for whole views of an image, or of WindowViews for "
            "windows of frames."
        )
    return cast(type[views.ViewMaker], part)


def build_views(
    views_config: dict[str, Any],
    grid_size: int,
    num_time_steps: int = 1,
    conditioning: Mapping[str, int] | None = None,
) -> Any:
    """Returns the view maker views.type names, given the other settings of the section and the sizes it takes.

    Args:
        views_config: the config's views section.
        grid_size: patches along a side of the encoder's input.
        num_time_steps: tubelets along time of a clip, 1 for an image.
        conditioning: the width of each column of a window that makes the conditioning, in the order they go in.
    """

    part = view_maker(views_config["type"])
    columns = conditioning or {}
    available = {
        **views_config,
        "grid_size": grid_size,
        "num_time_steps": num_time_steps,
        "conditioning_columns": tuple(columns),
    }
    return part(**{key: available[key] for key in constructor_arguments(part) if key in available})


def constructor_arguments(part: Callable[..., Any]) -> dict[str, inspect.Parameter]:
    """Returns the arguments part is built from, by name, with those of a class's base if it passes **kwargs on."""

    found: dict[str, inspect.Parameter] = {}
    bases = part.__mro__ if isinstance(part, type) else ()
    for constructor in [vars(base)["__init__"] for base in bases if "__init__" in vars(base)] or [part]:
        arguments = [a for a in inspect.signature(constructor).parameters.values() if a.name != "self"]
        named = [a for a in arguments if a.kind not in (a.VAR_POSITIONAL, a.VAR_KEYWORD)]
        found = {**{argument.name: argument for argument in named}, **found}
        if not any(argument.kind is argument.VAR_KEYWORD for argument in arguments):
            break
    return found


def projected_dimension(model_config: dict[str, Any]) -> int:
    """Returns the width of what the projector gives, which is the encoder's without one."""

    projects = model_config.get("projector", "none") != "none"
    return int(model_config["projector_dimension" if projects else "embedding_dimension"])


def build_predictor(
    model_config: dict[str, Any],
    vit: encoder.VisionTransformer,
    action_dimension: int = 0,
    state_dimension: int = 0,
    **options: Any,
) -> nn.Module:
    """Returns the predictor model.predictor names, for the patch grid of the encoder and the width of the projector.

    Its constructor is given those it takes of the predictor_ settings, without that prefix, the sizes and options.

    Args:
        model_config: the config's model section.
        vit: the encoder.
        action_dimension: how many columns of the conditioning are the action.
        state_dimension: how many columns after them are the state.
        options: what the method decides for itself, such as zero_init_mask_tokens.
    """

    part = lookup(PREDICTORS, model_config["predictor"], "model.predictor")
    settings = {
        key.removeprefix("predictor_"): value for key, value in model_config.items() if key.startswith("predictor_")
    }
    available = {
        **settings,
        "grid_size": vit.grid_size,
        "num_time_steps": vit.num_time_steps,
        "embedding_dimension": projected_dimension(model_config),
        "action_dimension": action_dimension,
        "state_dimension": state_dimension,
        "conditioning_dimension": action_dimension + state_dimension,
        **options,
    }
    return cast(nn.Module, part(**{name: available[name] for name in constructor_arguments(part) if name in available}))


def loss_arguments(chooser: str, passed: int, name: str) -> dict[str, inspect.Parameter]:
    """Returns what a function of the loss takes besides what a model gives it, by config key.

    Args:
        chooser: the config key that picks the function.
        passed: how many arguments a model gives it, which come first.
        name: the function's name in the registry of chooser.
    """

    part = REGISTRIES[chooser][name]
    try:
        arguments = [] if part is None else list(inspect.signature(part).parameters.values())
    except (TypeError, ValueError):  # some callables, such as those written in C, have no signature
        arguments = []
    by_position = [a for a in arguments if a.kind in (a.POSITIONAL_ONLY, a.POSITIONAL_OR_KEYWORD)]
    by_name = [a for a in arguments if a.kind in (a.POSITIONAL_OR_KEYWORD, a.KEYWORD_ONLY)]
    return {f"loss.{name}_{a.name}": a for a in by_name if a not in by_position[:passed]}


def setting_types(argument: inspect.Parameter, default: Any) -> tuple[type, ...]:
    """Returns the types a setting takes, the one to convert to first, or none if it takes any value as written."""

    # with `from __future__ import annotations` the annotation is a string.
    written = argument.annotation
    text = written if isinstance(written, str) else inspect.formatannotation(written)
    if written is argument.empty and default is not None:
        return (int, float) if type(default) is int else (type(default),)
    optional = re.fullmatch(r"(?:\w+\.)*Optional\[(.*)\]", text)
    names = {name.strip() for name in (f"{optional[1]} | None" if optional else text).split("|")}
    nullable = (types.NoneType,) if "None" in names or argument.default is None else ()
    return next(((kind, *nullable) for kind in (bool, int, float, str) if names - {"None"} == {kind.__name__}), ())


def setting_defaults(arguments: Mapping[str, inspect.Parameter]) -> dict[str, Any]:
    """Returns the default of each argument as a saved config gives it back, a tuple as a list, or None without one.

    An argument whose default a YAML file cannot hold, such as a function, is left out: it is not a setting.
    """

    defaults = {}
    for key, argument in arguments.items():
        default = None if argument.default is argument.empty else argument.default
        if type(default) is int and setting_types(argument, default)[:1] == (float,):  # margin: float = 1
            default = float(default)
        with contextlib.suppress(yaml.YAMLError):
            defaults[key] = yaml.safe_load(yaml.safe_dump(default))
    return defaults


def model_arguments(part: Callable[..., Any], prefix: str, passed: Collection[str]) -> dict[str, inspect.Parameter]:
    """Returns what part is built from that no shipped config has, by config key.

    A setting some shipped methods have stays theirs, or LeWM, which has one token a frame, would accept block_causal.

    Args:
        prefix: what the settings of its kind start with in the model section.
        passed: the arguments that its builder or the method gives it.
    """

    shipped = {key for _, config in shipped_configs().values() for key in config["model"]}
    own = {f"{prefix}{name}": a for name, a in constructor_arguments(part).items() if name not in passed}
    return {f"model.{key}": argument for key, argument in own.items() if key not in shipped}


def encoder_arguments(name: str) -> dict[str, inspect.Parameter]:
    """Returns what the encoder called name takes that the shipped ones do not, by config key."""

    return model_arguments(
        lookup(ENCODERS, name, "model.encoder"), "", constructor_arguments(encoder.VisionTransformer)
    )


def projector_arguments(name: str) -> dict[str, inspect.Parameter]:
    """Returns what the projector called name takes that the shipped ones do not, by config key."""

    width = next(iter(inspect.signature(PROJECTORS[name]).parameters), "")  # given by position, under any name
    return model_arguments(PROJECTORS[name], "projector_", {width, "embedding_dimension"})


def predictor_arguments(name: str) -> dict[str, inspect.Parameter]:
    """Returns what the predictor called name takes that no shipped config has, by config key."""

    return model_arguments(PREDICTORS[name], "predictor_", PREDICTOR_SIZES)


# map each config key whose parts have settings of their own to what returns those of one part.
OWN_ARGUMENTS: dict[str, Callable[[str], dict[str, inspect.Parameter]]] = {
    "model.encoder": encoder_arguments,
    "model.projector": projector_arguments,
    "model.predictor": predictor_arguments,
    # an argument delta of the function huber is the setting loss.huber_delta.
    "loss.prediction": functools.partial(loss_arguments, "loss.prediction", 2),
    "loss.target_normalization": functools.partial(loss_arguments, "loss.target_normalization", 1),
    "loss.regularizer": functools.partial(loss_arguments, "loss.regularizer", 2),
}


def own_settings(config: dict[str, Any]) -> dict[str, tuple[type, ...]]:
    """Returns the `setting_types` of each setting of the parts config can pick from, by key.

    They are those of every such part, because the override that picks one may come after those that set it up.
    """

    found: dict[str, tuple[type, ...]] = {}
    for key, arguments in OWN_ARGUMENTS.items():
        section, chooser = key.split(".")
        if isinstance(config.get(section), dict) and chooser in config[section]:
            # the parts of model share their keys, so the chosen one comes last.
            for name in sorted(REGISTRIES[key], key=lambda name: name == config[section][chooser]):
                taken = arguments(name)
                found |= {each: setting_types(taken[each], value) for each, value in setting_defaults(taken).items()}
    return found


def build_loss_part(loss_config: dict[str, Any], chooser: str) -> Any:
    """Returns the function that the config key chooser names, with the settings of its own the config has."""

    name = loss_config[chooser.removeprefix("loss.")]
    part = lookup(REGISTRIES[chooser], name, chooser)
    settings = {f"loss.{key}": value for key, value in loss_config.items()}
    given = {a.name: settings[key] for key, a in OWN_ARGUMENTS[chooser](name).items() if key in settings}
    return functools.partial(part, **given) if part and given else part


def build_loss(loss_config: dict[str, Any]) -> dict[str, Any]:
    """Returns the parts the config's loss section names, as arguments of a model's constructor.

    regularize_target is only among them if the section has a regularizer_input.
    """

    parts = {
        "prediction_loss": build_loss_part(loss_config, "loss.prediction"),
        "target": lookup(targets.TARGETS, loss_config["target"], "loss.target"),
        "regularizer": build_loss_part(loss_config, "loss.regularizer"),
        "regularizer_weight": loss_config["regularizer_weight"],
        "target_normalization": build_loss_part(loss_config, "loss.target_normalization"),
    }
    if "regularizer_input" in loss_config:
        parts["regularize_target"] = lookup(
            REGULARIZER_INPUTS, loss_config["regularizer_input"], "loss.regularizer_input"
        ).includes_target
    return parts


def check_own_settings(config: dict[str, Any], chooser: str) -> None:
    """Raises ValueError for a setting that the part the config key chooser names needs and lacks."""

    section, picked = chooser.split(".")
    name = config[section][picked]
    taken = OWN_ARGUMENTS[chooser](name)
    keys = {f"{section}.{key}" for key in config[section]}
    missing = [key for key, argument in taken.items() if argument.default is argument.empty and key not in keys]
    if missing:
        raise ValueError(
            f"{chooser} is {name!r}, which needs {', '.join(missing)}. Set it on the command line or in the "
            "config file."
        )


def check_regularizer_input(loss_config: dict[str, Any]) -> None:
    """Raises NeedsSetting for a regulariser on targets that get no gradient."""

    sees_target = loss_config["regularizer"] != "none" and loss_config["regularizer_input"] == "context_and_target"
    # the weights of an EMA copy take no gradient, whatever its target says.
    trained = [name for name, target in targets.TARGETS.items() if target.gradient and not target.copies]
    if sees_target and loss_config["target"] not in trained:
        raise NeedsSetting(
            f"loss.regularizer_input is 'context_and_target', which needs loss.target={' or '.join(trained)}: with "
            f"{loss_config['target']!r} no gradient reaches the target's embeddings.",
            "loss.target",
            trained,
        )


def check_no_copy(loss_config: dict[str, Any]) -> None:
    """Raises ValueError for a target made by an EMA copy, for a method that keeps none."""

    target = loss_config["target"]
    if targets.TARGETS[target].copies:
        raise ValueError(
            f"loss.target is {target!r}, but this method keeps no EMA copy of its encoder. Use stopgrad or backprop."
        )


def check_predictor(model_config: dict[str, Any], provides: str | None) -> None:
    """Raises ValueError for a predictor the method cannot feed.

    Args:
        provides: what the method gives a predictor besides the context: "positions", "conditioning" or None.
    """

    name = model_config["predictor"]
    part = lookup(PREDICTORS, name, "model.predictor")
    if part.requires is not None and part.requires != provides:
        raise ValueError(
            f"model.predictor is {name!r}, which requires {part.requires}, but this method has {provides or 'none'}."
        )
    if part.requires is None and provides == "positions":
        raise ValueError(
            f"model.predictor is {name!r}, which reads no positions, but this method predicts masked positions."
        )
    missing = [
        f"model.predictor_{argument.name}"
        for argument in constructor_arguments(part).values()
        if argument.default is argument.empty
        and argument.name not in PREDICTOR_SIZES
        and f"predictor_{argument.name}" not in model_config
    ]
    if missing:
        raise ValueError(f"model.predictor is {name!r}, which needs {', '.join(missing)}, not in this method's config.")


def view_arguments(name: str) -> dict[str, inspect.Parameter]:
    """Returns what the constructor of the view maker called name takes of the views section, by config key."""

    arguments = constructor_arguments(view_maker(name)).items()
    return {f"views.{key}": argument for key, argument in arguments if key not in VIEW_SIZES}


def check_views(views_config: dict[str, Any]) -> None:
    """Raises ValueError unless the views section has every setting its view maker needs and none it does not take."""

    name = views_config["type"]
    taken = view_arguments(name)
    given = [f"views.{key}" for key in views_config if key != "type"]
    unknown = [key for key in given if key not in taken]
    if unknown:
        raise ValueError(
            f"views.type is {name!r}, which does not take {', '.join(unknown)}. "
            f"It takes: {', '.join(key.removeprefix('views.') for key in taken) or 'none'}. "
            "In the config file, give views the settings of its type and no others."
        )
    missing = [key for key, argument in taken.items() if argument.default is argument.empty and key not in given]
    if missing:
        raise ValueError(f"views.type is {name!r}, which needs {', '.join(missing)} in the config file.")


def record_defaults(config: dict[str, Any]) -> None:
    """Sets, in place, the settings of its parts that the config leaves out to their defaults.

    A run's saved config then holds the values it trained with, and a changed default is a changed setting.

    Raises:
        ValueError: if there is no such view maker.
    """

    for chooser, arguments in (*OWN_ARGUMENTS.items(), ("views.type", view_arguments)):
        section, chosen = chooser.split(".")
        settings = config.get(section) or {}
        name = settings.get(chosen)
        if name is None or (name not in REGISTRIES[chooser] and chooser not in TAKES_OUTSIDE):
            continue  # `check` refuses an unknown name
        taken = arguments(name)
        for key, default in setting_defaults(taken).items():
            if taken[key].default is not inspect.Parameter.empty:
                settings.setdefault(key.removeprefix(f"{section}."), default)


def check_masks(config: dict[str, Any], num_time_steps: int = 1) -> None:
    """Raises ValueError for views or a predictor that a method predicting masked positions cannot use.

    Args:
        num_time_steps: tubelets along time of the clips it trains on, 1 for images.
    """

    model, name = config["model"], config["views"]["type"]
    part = view_maker(name)
    if part.provides != "positions":
        raise ValueError(f"views.type is {name!r}, which makes no masks, but this method predicts masked positions.")
    if num_time_steps > 1 and "num_time_steps" not in constructor_arguments(part):
        raise ValueError(f"views.type is {name!r}, which masks images, but this method trains on clips.")
    grid_size = model["image_size"] // model["patch_size"]
    maker = build_views(config["views"], grid_size, num_time_steps)
    if not maker.num_masks:
        raise ValueError(
            f"views.type is {name!r}, whose num_masks is {maker.num_masks}, but this method needs at least one mask."
        )
    check_predictor(model, part.provides)
    num_tokens = grid_size**2 * num_time_steps
    check_one_batch(
        config, maker, lambda batch: views.check_masks(batch.masks, maker.num_masks, len(batch.inputs), num_tokens)
    )


def check_augmented(config: dict[str, Any]) -> None:
    """Raises ValueError for views or a predictor that a method comparing the views of an image cannot use."""

    model, name = config["model"], config["views"]["type"]
    provides = view_maker(name).provides
    if provides is not None:
        raise ValueError(
            f"views.type is {name!r}, which gives {provides}, but this method compares whole views of an image."
        )
    maker = build_views(config["views"], model["image_size"] // model["patch_size"])
    check_predictor(model, provides)
    batch_size = config["data"]["batch_size"]
    check_one_batch(config, maker, lambda batch: views.check_augmented(batch, batch_size, maker.num_views))


def check_windows(config: dict[str, Any], conditioning: Mapping[str, int]) -> None:
    """Raises ValueError for views or a predictor that a method predicting the next frame of a window cannot use.

    Args:
        conditioning: as `build_views` takes it.
    """

    model, name = config["model"], config["views"]["type"]
    provides = view_maker(name).provides
    if provides != "conditioning":
        raise ValueError(
            f"views.type is {name!r}, which gives {provides or 'whole views of an image'}, but this method trains on "
            "windows of frames with a conditioning for each."
        )
    check_predictor(model, provides)
    maker = build_views(config["views"], model["image_size"] // model["patch_size"], conditioning=conditioning)
    if maker.num_frames < 2:
        raise ValueError(
            f"views.type is {name!r}, whose num_frames is {maker.num_frames}, but a window needs at least 2: one to "
            "predict from and the one after it."
        )


def check_one_batch(config: dict[str, Any], maker: views.ViewMaker, check: Callable[[views.Batch], None]) -> None:
    """Runs check on one batch that maker makes of noise, and leaves torch's generator as it was.

    Raises:
        ValueError: if maker cannot make the batch or check refuses it.
    """

    model, batch_size = config["model"], config["data"]["batch_size"]
    chosen = f"views.type is {config['views']['type']!r}"
    frames = [model["num_frames"]] if "num_frames" in model else []
    with torch.random.fork_rng(devices=[]):
        image = torch.randn(3, *frames, model["image_size"], model["image_size"])
        # two labels, so that views of different images next to each other do not pass for those of one.
        noise: Any = [(image, index % 2) for index in range(batch_size)]
        try:
            data: Any = maker.wrap(noise)
            samples = [data[index % len(data)] for index in range(batch_size)]
        except Exception as error:  # its wrap may need what only the real dataset has.
            logger.warning(f"{chosen}, whose wrap does not take a plain list, so its batches are not checked: {error}")
            return
        try:
            check(maker(samples))
        except (RuntimeError, ValueError) as error:
            raise ValueError(f"{chosen}, which cannot make a batch to train on: {error}") from error


def check_num_frames(key: str, num_frames: int, tubelet_size: int) -> None:
    """Raises ValueError unless the num_frames that config key gives make a clip that tubelets fill."""

    if num_frames < 2:
        raise ValueError(f"{key} is {num_frames}, but a clip needs at least 2 frames.")
    if num_frames % tubelet_size:
        raise ValueError(f"{key} is {num_frames}, not a multiple of model.tubelet_size, {tubelet_size}.")


def used_only_by(key: str) -> tuple[str, list[str]] | None:
    """Returns the key that picks a part and the names of those that use the setting key, or None if it is for all."""

    if key in USED_ONLY_BY:
        chooser, uses = USED_ONLY_BY[key]
        return chooser, [name for name, part in REGISTRIES[chooser].items() if uses(part)]
    for chooser, arguments in OWN_ARGUMENTS.items():
        names = [name for name in REGISTRIES[chooser] if key in arguments(name)]
        if names:
            return chooser, names
    return None


def check(config: dict[str, Any], overrides: Sequence[str] = ()) -> None:
    """Raises ValueError unless every part the config names is in its registry, the heads of the encoder and of the
    predictor divide their widths, patches fill the input, the projector gives a vector and every override is used.

    A key the config does not have is skipped: V-JEPA 2-AC has no projector, target or regulariser to choose.

    Args:
        overrides: the section.key=value settings given on the command line. One that only a part the config
            did not choose uses would change nothing, so it is refused. So is one in the config itself, if only
            an encoder, projector, prediction loss or target normalisation that is not chosen uses it.
    """

    for key, registry in REGISTRIES.items():
        section, name = key.split(".")
        if name in config.get(section, {}) and key not in TAKES_OUTSIDE:
            lookup(registry, config[section][name], key)
    if "views" in config:
        check_views(config["views"])
    for chooser in OWN_ARGUMENTS:
        section, name = chooser.split(".")
        if name in config.get(section, {}) and chooser != "model.predictor":  # `check_predictor` does it
            check_own_settings(config, chooser)
    model = config.get("model", {})
    if "projector" in model:
        check_projector(model["projector"])
    for heads, name in (("num_heads", "embedding_dimension"), ("predictor_num_heads", "predictor_dimension")):
        if heads in model and name in model and model[name] % model[heads]:
            raise ValueError(f"model.{heads} is {model[heads]}, which does not divide model.{name}, {model[name]}.")
    if "image_size" in model and model["image_size"] % model["patch_size"]:
        raise ValueError(
            f"model.image_size is {model['image_size']}, not a multiple of model.patch_size, {model['patch_size']}."
        )
    if model.get("projector", "none") != "none" and model["projector_dimension"] < 1:
        raise ValueError(f"model.projector_dimension is {model['projector_dimension']}. Set it to 1 or more.")
    if "num_frames" in model:
        check_num_frames("model.num_frames", model["num_frames"], model["tubelet_size"])
    typed = [override.split("=", 1)[0] for override in overrides]
    # a file may keep the settings of a regulariser or predictor it does not choose, as the shipped ones do.
    choosers = [key for key in OWN_ARGUMENTS if key not in ("model.predictor", "loss.regularizer")]
    own = {key for chooser in choosers for name in REGISTRIES[chooser] for key in OWN_ARGUMENTS[chooser](name)}
    written = [f"{section}.{name}" for section in ("model", "loss") for name in config.get(section, {})]
    for key in [*typed, *(key for key in written if key in own)]:
        if key.startswith("model.predictor_") and "predictor" in model:
            setting = key.removeprefix("model.predictor_")
            if setting not in constructor_arguments(PREDICTORS[model["predictor"]]):
                raise ValueError(f"{key} is not used when model.predictor is {model['predictor']!r}.")
        used = used_only_by(key)
        if used is None:
            continue
        chooser, choices = used
        section, name = chooser.split(".")
        chosen = config.get(section, {}).get(name)
        if chosen is not None and chosen not in choices:
            raise NeedsSetting(
                f"{key} is only used when {chooser} is {' or '.join(choices)}, and it is {chosen!r}.", chooser, choices
            )
        is_mlp = PROJECTORS.get(model.get("projector")) is projector.MLPProjector
        if key == "model.projector_activation" and is_mlp and not model["projector_hidden"]:
            raise ValueError(f"{key} is only used between layers, and model.projector_hidden is [], which leaves one.")
