"""The parts a method is built from, each chosen by name in the config."""

import contextlib
import difflib
import functools
import inspect
import logging
import pathlib
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar, cast

import torch
import yaml
from torch import nn
from torch.utils.data import Dataset

from jepa_playground import encoder, losses, predictor, projector, regularizers, targets, views
from jepa_playground.config import import_outside, outside_code, shipped_configs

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
# an argument after (embeddings, step) is the setting <name>_<argument> of the config's loss section.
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
# map config key to the key that picks a part and a test of which parts use the setting. `regularizer_arguments` gives
# the settings of one regulariser alone.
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


def check_projector(name: str) -> None:
    """Raises ValueError unless the projector called name can be given what `build_projector` gives it."""

    try:
        inspect.signature(PROJECTORS[name]).bind(None, hidden=None, activation=None, dimension=None)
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
) -> views.CheckedViews:
    """Returns the view maker views.type names, given the other settings of the section and the sizes it takes.

    Args:
        views_config: the config's views section.
        grid_size: patches along a side of the encoder's input.
        num_time_steps: tubelets along time of a clip, 1 for an image.
        conditioning: the width of each column of a window that makes the conditioning, in the order they go in.

    Raises:
        ValueError: if the view maker does not say how many masks, whole views or frames it makes of an input.
    """

    name = views_config["type"]
    part = view_maker(name)
    columns = conditioning or {}
    available = {
        **views_config,
        "grid_size": grid_size,
        "num_time_steps": num_time_steps,
        "conditioning_columns": tuple(columns),
    }
    with outside_code("views.type", name):
        maker = part(**{key: available[key] for key in constructor_arguments(part) if key in available})
    counts = {None: ["num_views"], "conditioning": ["num_frames"]}
    missing = [each for each in ["num_masks", *counts.get(maker.provides, [])] if not hasattr(maker, each)]
    if missing:
        raise ValueError(f"views.type is {name!r}, a class without {' or '.join(missing)}, which it must have.")
    return views.CheckedViews(maker, name, grid_size**2 * num_time_steps, sum(columns.values()))


def constructor_arguments(part: type) -> dict[str, inspect.Parameter]:
    """Returns the arguments part is built from, by name, with those of its base if it passes **kwargs on."""

    found: dict[str, inspect.Parameter] = {}
    for base in part.__mro__:
        if "__init__" not in vars(base):
            continue
        _, *arguments = inspect.signature(vars(base)["__init__"]).parameters.values()  # without self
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


def regularizer_arguments(name: str) -> dict[str, inspect.Parameter]:
    """Returns what the regulariser called name takes after (embeddings, step), by config key."""

    part = REGULARIZERS[name]
    try:
        arguments = [] if part is None else list(inspect.signature(part).parameters.values())
    except (TypeError, ValueError):  # some callables, such as those written in C, have no signature
        arguments = []
    by_position = [a for a in arguments if a.kind in (a.POSITIONAL_ONLY, a.POSITIONAL_OR_KEYWORD)]
    by_name = [a for a in arguments if a.kind in (a.POSITIONAL_OR_KEYWORD, a.KEYWORD_ONLY)]
    return {f"loss.{name}_{a.name}": a for a in by_name if a not in by_position[:2]}


def setting_defaults(arguments: Mapping[str, inspect.Parameter]) -> dict[str, Any]:
    """Returns the default of each argument as a saved config gives it back, a tuple as a list.

    Without a default it is the type the argument is annotated with, or None if that is not bool, int,
    float or str. An argument whose default a YAML file cannot hold, such as a function, is left out: it is not a
    setting.
    """

    scalars: dict[str, type] = {kind.__name__: kind for kind in (bool, int, float, str)}
    defaults: dict[str, Any] = {}
    for key, argument in arguments.items():
        # with `from __future__ import annotations` the annotation is a string.
        declared = scalars.get(str(getattr(argument.annotation, "__name__", argument.annotation)))
        if argument.default is argument.empty:
            defaults[key] = declared
            continue
        whole = declared is float and type(argument.default) is int  # margin: float = 1
        default = float(argument.default) if whole else argument.default
        with contextlib.suppress(yaml.YAMLError):
            defaults[key] = yaml.safe_load(yaml.safe_dump(default))
    return defaults


def shipped_keys(section: str) -> set[str]:
    """Returns every key that some shipped config has in section."""

    return {key for _, config in shipped_configs().values() for key in config[section]}


def predictor_arguments(name: str) -> dict[str, inspect.Parameter]:
    """Returns what the constructor of the predictor called name takes that no shipped config has, by config key.

    A setting some shipped methods have stays theirs, or LeWM, which has one token a frame, would accept block_causal.
    """

    shipped = shipped_keys("model")
    arguments = constructor_arguments(PREDICTORS[name]).items()
    own = {f"predictor_{key}": argument for key, argument in arguments if key not in PREDICTOR_SIZES}
    return {f"model.{key}": argument for key, argument in own.items() if key not in shipped}


# each config key whose parts have settings of their own, with what returns those of one part.
OWN_ARGUMENTS: tuple[tuple[str, Callable[[str], dict[str, inspect.Parameter]]], ...] = (
    ("loss.regularizer", regularizer_arguments),
    ("model.predictor", predictor_arguments),
)


def section_of(config: dict[str, Any], name: str) -> dict[str, Any]:
    """Returns the section of config called name, or an empty one if there is none or it is a single value."""

    section = config.get(name)
    return section if isinstance(section, dict) else {}


def own_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Returns the default of each setting that the regularisers and predictors config can pick from take, by key.

    They are those of every such part, because the override that picks one may come after those that set it up. One
    without a default is as `setting_defaults` gives it.
    """

    found: dict[str, Any] = {}
    for key, arguments in OWN_ARGUMENTS:
        section, chooser = key.split(".")
        if chooser in section_of(config, section):
            for name in REGISTRIES[key]:
                found |= setting_defaults(arguments(name))
    return found


def build_regularizer(loss_config: dict[str, Any]) -> Callable[[torch.Tensor, int], torch.Tensor] | None:
    """Returns the regulariser loss.regularizer names, with the settings of its own the config has, or None for none."""

    name = loss_config["regularizer"]
    regularizer = lookup(REGULARIZERS, name, "loss.regularizer")
    settings = {f"loss.{key}": value for key, value in loss_config.items()}
    given = {a.name: settings[key] for key, a in regularizer_arguments(name).items() if key in settings}
    return functools.partial(regularizer, **given) if regularizer and given else regularizer


def build_loss(loss_config: dict[str, Any]) -> dict[str, Any]:
    """Returns the parts the config's loss section names, as arguments of a model's constructor.

    regularize_target is only among them if the section has a regularizer_input.
    """

    parts = {
        "prediction_loss": lookup(PREDICTION_LOSSES, loss_config["prediction"], "loss.prediction"),
        "target": lookup(targets.TARGETS, loss_config["target"], "loss.target"),
        "regularizer": build_regularizer(loss_config),
        "regularizer_weight": loss_config["regularizer_weight"],
        "target_normalization": lookup(
            targets.TARGET_NORMALIZATIONS, loss_config["target_normalization"], "loss.target_normalization"
        ),
    }
    if "regularizer_input" in loss_config:
        parts["regularize_target"] = lookup(
            REGULARIZER_INPUTS, loss_config["regularizer_input"], "loss.regularizer_input"
        ).includes_target
    return parts


def check_regularizer_settings(loss_config: dict[str, Any]) -> None:
    """Raises ValueError for a setting that the chosen regulariser needs and lacks."""

    name = loss_config["regularizer"]
    missing = [
        key
        for key, argument in regularizer_arguments(name).items()
        if argument.default is argument.empty and key.removeprefix("loss.") not in loss_config
    ]
    if missing:
        raise ValueError(
            f"loss.regularizer is {name!r}, which needs {', '.join(missing)}. Set it on the command line or in the "
            "config file."
        )


def check_misspelt_settings(config: dict[str, Any]) -> None:
    """Raises ValueError for a key that looks like a setting of a regulariser or predictor, but that none takes.

    A method of your own may have keys that only it reads, so a key that its code names is not refused.
    """

    own = own_settings(config)
    for chooser, _ in OWN_ARGUMENTS:
        section, name = chooser.split(".")
        settings = section_of(config, section)
        if name not in settings:
            continue
        shipped = shipped_keys(section)
        taken = {key for key in shipped if key.startswith(f"{name}_")}
        taken |= {key.removeprefix(f"{section}.") for key in own if key.startswith(f"{section}.")}
        for key in sorted(map(str, settings.keys() - shipped - taken)):
            prefixes = (f"{name}_", f"{settings[name]}_")
            alike = key.startswith(prefixes) or difflib.get_close_matches(key, taken, cutoff=0.8)
            folder = method_folder(config)
            if not alike or (folder is not None and names_word(folder, key)):
                continue
            nor_method = "" if folder is None else f" and no code in {folder} names it"
            raise ValueError(
                f"Unknown config key {section}.{key}. No {name} takes it{nor_method}. The settings of a {name} under "
                f"{section}: {', '.join(sorted(taken))}."
            )


def method_folder(config: dict[str, Any]) -> pathlib.Path | None:
    """Returns the folder of the train module that the config's variant names, or None for a shipped method."""

    module = sys.modules.get(str(config.get("variant")))
    return None if module is None or module.__file__ is None else pathlib.Path(module.__file__).parent


def names_word(folder: pathlib.Path, word: str) -> bool:
    """Returns whether a Python file in folder, or in a folder within it, has word in its text."""

    pattern = re.compile(rf"\b{re.escape(word)}\b")
    return any(pattern.search(file.read_text("utf-8", "ignore")) for file in folder.rglob("*.py"))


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
        own = predictor_arguments(name)
        hint = ". Set it on the command line or in the config file."
        if any(key not in own for key in missing):
            hint = ", not in this method's config."
        raise ValueError(f"model.predictor is {name!r}, which needs {', '.join(missing)}{hint}")


def check_views(views_config: dict[str, Any]) -> None:
    """Raises ValueError unless the views section has every setting its view maker needs and none it does not take."""

    name = views_config["type"]
    taken = {
        key: argument for key, argument in constructor_arguments(view_maker(name)).items() if key not in VIEW_SIZES
    }
    unknown = [f"views.{key}" for key in views_config if key != "type" and key not in taken]
    if unknown:
        raise ValueError(
            f"views.type is {name!r}, which does not take {', '.join(unknown)}. "
            f"It takes: {', '.join(taken) or 'none'}. "
            "In the config file, give views the settings of its type and no others."
        )
    missing = [
        f"views.{key}"
        for key, argument in taken.items()
        if argument.default is argument.empty and key not in views_config
    ]
    if missing:
        raise ValueError(f"views.type is {name!r}, which needs {', '.join(missing)} in the config file.")


def record_defaults(config: dict[str, Any]) -> None:
    """Sets, in place, the settings of its parts that the config leaves out to their defaults.

    A run's saved config then holds the values it trained with, and a changed default is a changed setting.

    Raises:
        ValueError: if there is no such view maker or a YAML file cannot hold one of its defaults.
    """

    for chooser, arguments in OWN_ARGUMENTS:
        part_section, chosen = chooser.split(".")
        settings = section_of(config, part_section)
        if settings.get(chosen) not in REGISTRIES[chooser]:
            continue  # `check` refuses an unknown name
        taken = arguments(settings[chosen])
        for key, default in setting_defaults(taken).items():
            if taken[key].default is not inspect.Parameter.empty:
                settings.setdefault(key.removeprefix(f"{part_section}."), default)

    if "views" not in config:
        return
    section = config["views"]
    name = section["type"]
    for key, argument in constructor_arguments(view_maker(name)).items():
        if key in VIEW_SIZES or key in section or argument.default is argument.empty:
            continue
        try:
            # as reading the saved config gives it back: a tuple as a list.
            section[key] = yaml.safe_load(yaml.safe_dump(argument.default))
        except yaml.YAMLError:
            raise ValueError(
                f"views.type is {name!r}, whose default for {key} is {argument.default!r}, which a config file cannot "
                "hold. Make it a number, a string, a boolean, null, or a list or mapping of those."
            ) from None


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
    maker = build_views(config["views"], model["image_size"] // model["patch_size"], num_time_steps)
    if not maker.num_masks:
        raise ValueError(
            f"views.type is {name!r}, whose num_masks is {maker.num_masks}, but this method needs at least one mask."
        )
    check_predictor(model, part.provides)
    frames = [model["num_frames"]] if "num_frames" in model else []
    try_batch(maker, (3, *frames, model["image_size"], model["image_size"]), config["data"]["batch_size"])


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
    try_batch(maker, (3, model["image_size"], model["image_size"]), config["data"]["batch_size"])


def check_windows(
    config: dict[str, Any], conditioning: Mapping[str, int], windows: Callable[[int], Dataset] | None = None
) -> None:
    """Raises ValueError for views or a predictor that a method predicting the next frame of a window cannot use.

    Args:
        conditioning: as `build_views` takes it.
        windows: windows(T) returns the training windows of T frames to try the views on, for a method that can read
            them at once. None tries them on noise.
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
    input_shape = (maker.num_frames, 3, model["image_size"], model["image_size"])
    dataset = None if windows is None else windows(maker.num_frames)
    try_batch(maker, input_shape, config["data"]["batch_size"], conditioning, dataset)


def try_batch(
    maker: views.CheckedViews,
    input_shape: tuple[int, ...],
    batch_size: int,
    conditioning: Mapping[str, int] | None = None,
    dataset: Dataset | None = None,
) -> None:
    """Makes one batch and leaves torch's generator as it was. Warns of targets the context shows.

    Args:
        input_shape: that of one input the model takes.
        conditioning: as `build_views` takes it. The batch is then of windows, not of (input, label) pairs.
        dataset: what to make the batch of. None makes it of noise.

    Raises:
        ValueError: if a model cannot train on the batch, or the package refuses to make it.
        OutsideError: if the view maker's own code raises an error.
    """

    chosen = f"views.type is {maker.name!r}"
    with torch.random.fork_rng(devices=[]):
        source: Any
        if dataset is not None:
            source = dataset
        elif conditioning is None:
            image = torch.randn(*input_shape)
            # two labels, so that views of different images next to each other do not pass for those of one.
            source = [(image, index % 2) for index in range(batch_size)]
        else:
            columns = {name: torch.randn(input_shape[0], width) for name, width in conditioning.items()}
            pixels = torch.randint(0, 256, input_shape, dtype=torch.uint8).movedim(-3, -1)
            source = [{"pixels": pixels, **columns}] * batch_size
        try:
            data: Any = maker.wrap(source)
            if not len(data):
                raise ValueError(
                    f"There is nothing to train on: the dataset has {len(source)} samples and views.type, "
                    f"{maker.name!r}, keeps none of them."
                )
            samples = [data[index % len(data)] for index in range(batch_size)]
        except Exception as error:  # its wrap may need what only the real dataset has.
            if dataset is not None:
                raise
            logger.warning(
                f"{chosen}, whose wrap does not take a plain list of samples, so no batch was tried before the run: "
                f"{error}"
            )
            return
        try:
            batch = maker(samples)
        except RuntimeError as error:
            raise ValueError(f"{chosen}, which cannot make a batch: {error}") from error
    if not batch.masks:
        if batch.inputs.shape[1:] != input_shape:
            raise ValueError(
                f"{chosen}, which made inputs of shape {list(batch.inputs.shape[1:])}, but the model takes "
                f"{list(input_shape)}."
            )
        return
    shown = views.visible_share(batch.masks)
    if shown:
        logger.warning(
            f"{chosen}, whose context shows {shown:.1%} of the tokens to predict in the one batch tried before the "
            "run. Later batches are not checked for this."
        )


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
    names = [name for name in REGULARIZERS if key in regularizer_arguments(name)]
    return ("loss.regularizer", names) if names else None


def check(config: dict[str, Any], overrides: Sequence[str] = ()) -> None:
    """Raises ValueError unless every part the config names is in its registry, the heads of the encoder and of the
    predictor divide their widths, patches fill the input, the projector gives a vector and every override is used.

    A key the config does not have is skipped: V-JEPA 2-AC has no projector, target or regulariser to choose.

    Args:
        overrides: the section.key=value settings given on the command line. One that only a part the config
            did not choose uses would change nothing, so it is refused.
    """

    for key, registry in REGISTRIES.items():
        section, name = key.split(".")
        if name in config.get(section, {}) and key not in TAKES_OUTSIDE:
            lookup(registry, config[section][name], key)
    if "views" in config:
        check_views(config["views"])
    if "regularizer" in config.get("loss", {}):
        check_regularizer_settings(config["loss"])
    check_misspelt_settings(config)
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
    for override in overrides:
        key = override.split("=", 1)[0]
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
