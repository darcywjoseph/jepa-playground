"""Read a YAML config and apply `dotted.key=value` overrides from the command line."""

import contextlib
import functools
import importlib
import os
import pathlib
import re
import sysconfig
import traceback
import types
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import yaml

# how often a run logs and how much: this changes what a benchmark measures, but no other result.
LOG_SETTINGS = {"logging.log_every", "logging.diagnostics_every", "logging.diagnostics"}
# the datasets whose files are the same in any data.data_dir. The folder of any other decides what is in the dataset:
# Kinetics-400 is as many of its parts as were put there.
DOWNLOADED_DATASETS = ("cifar10", "cifar100", "imagenette")
# what a resume may change, so that a run can move to another folder or machine.
RESUME_MAY_CHANGE = LOG_SETTINGS | {
    "run.resume",
    "run.dir",
    "runtime.device",
    "runtime.amp",
    "runtime.compile",
    "data.data_dir",
    "data.num_workers",
    "logging.media_every",
    "logging.snapshot_every",
}

NULL_TYPES: dict[str, type] = {
    "max_steps": int,
    "diagnostics_every": int,
    "media_every": int,
    "snapshot_every": int,
    "knn_every": int,
    "grad_clip": float,
    "pretrain_checkpoint": str,
    "encoder_checkpoint": str,
}

# sections whose order counts, and which may hold keys the shipped config does not have.
OPEN_SECTIONS = {"data.augmentations"}

# where the value that a new one must fit comes from, for an error.
IN_CONFIG, BY_DEFAULT = "in the config", "by default"

ANY_LENGTH = {"num_target_blocks", "spatial_scales", "projector_hidden"}


# where the code that a user did not write is installed.
LIBRARIES = tuple(sysconfig.get_path(name) + os.sep for name in ("stdlib", "purelib", "platlib"))


class OutsideError(Exception):
    """An error raised by code from outside the package. No command catches it, so its traceback is shown."""


class Loader(yaml.SafeLoader):
    """A safe YAML loader that reads 3e-4 and 1.0e5 as floats, as YAML 1.2 does, not as strings."""


# YAML 1.1, which PyYAML follows, wants a dot and a signed exponent, as in 3.0e-4.
Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9_]+)[eE][-+]?[0-9]+$"),
    list("-+0123456789."),
)


def compared(key: str, setting: Any) -> Any:
    """Returns setting as a resume compares it and a run name shows it: a dataset file by its name alone."""

    return pathlib.PurePath(setting).stem if key == "data.path" and isinstance(setting, str) else setting


def flatten(section: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Returns the values nested in section by dotted key."""

    flat: dict[str, Any] = {}
    for name, value in section.items():
        key = f"{prefix}{name}"
        if isinstance(value, dict) and key in OPEN_SECTIONS:
            flat[key] = list(value)  # augmentations run in the order they are listed
        if isinstance(value, dict) and value:
            flat |= flatten(value, f"{key}.")
        else:
            flat.setdefault(key, value)
    return flat


def experiment_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Returns what the seeds of one experiment share: config without `run`, LOG_SETTINGS and a download's folder."""

    data = config.get("data")
    downloaded = isinstance(data, dict) and data.get("dataset") in DOWNLOADED_DATASETS
    ignored = LOG_SETTINGS | ({"data.data_dir"} if downloaded else set())
    return {
        section: {name: setting for name, setting in value.items() if f"{section}.{name}" not in ignored}
        if isinstance(value, dict)
        else value
        for section, value in config.items()
        if section != "run"
    }


def load_config(path: str, overrides: Sequence[str] = (), check_shipped: bool = True) -> dict[str, Any]:
    """Reads a YAML config into nested dicts, then applies each override in order.

    An override is `dotted.key=value`. The key must already be in the config, or be one that
    `components.own_settings` lists, and name a value, not a section. The value is read as YAML, as the
    file is, and must have the existing value's type, except: an existing null takes a value of the type
    NULL_TYPES gives its last name, or any value if it gives none; null is accepted for a key that is
    null or whose last name is in NULL_TYPES; an int is accepted for a float; a float with no fractional
    part is accepted for an int. A bool never stands in for a number, or a number for a bool. A list
    keeps its length, unless its last name is in ANY_LENGTH, and each item is checked the same way. A
    setting of `components.own_settings` is checked against its default instead of the existing value: it
    may be null if its argument may be None, and a list may have any length, and any items if those of the
    default differ in type. A tuple, which only a setting given in code has, takes one value, a list or
    values separated by commas, each checked against its first item.

    For example, the override `optimization.lr=3e-4` sets the learning rate to the float 0.0003.

    With check_shipped, a file whose `variant` is one the toolkit ships a config for is checked against
    that config the same way, as if each of its values were an override of it: a key the shipped config
    does not have is refused, and so is a key it has that the file leaves out. A views section of another
    views.type is left to `components.check`, as its keys are those of another view maker. In the file of a
    method of your own, only the settings that `components.own_settings` lists are checked, for their type.

    Args:
        path: Path to a .yaml file whose top level is a mapping, or the name of a shipped config as
            `jepa-playground config` lists it, e.g. ijepa/cifar10_IJEPA. A file at the path comes first.
        overrides: Strings of the form `section.key=value`, e.g. `phases.pretrain.max_steps=100`. A later
            override of the same key wins.
        check_shipped: False for the config a run was trained with, which is read as it is, even if a key
            it has was since dropped from the shipped config.

    Returns:
        The config as nested dicts, e.g. config["optimization"]["lr"]. Each call returns a new dict.

    Raises:
        FileNotFoundError: if path is neither a file nor the name of a shipped config.
        ValueError: if the file's top level is not a mapping, the file does not fit its variant's shipped
            config, or an override is malformed, names a key the config does not have, names a whole section,
            or gives a value of the wrong type.
    """

    with open(config_file(path)) as file:
        config = yaml.load(file, Loader)

    if not isinstance(config, dict):
        found = "nothing" if config is None else f"a {type(config).__name__}"
        raise ValueError(f"{path} must hold a mapping of config keys at its top level, but it holds {found}.")

    shipped = shipped_configs().get(str(config.get("variant")))
    if check_shipped and shipped is not None:
        try:
            _fit(config, shipped[1], _own_settings(config))
        except ValueError as error:
            raise ValueError(f"{path} does not fit {shipped[0]}, the config it is checked against: {error}") from None
    elif check_shipped:
        for key, (default, nullable) in _own_settings(config).items():
            section, _, name = key.partition(".")
            if name in config[section]:
                try:
                    config[section][name] = _convert(key, default, config[section][name], None, BY_DEFAULT, nullable)
                except ValueError as error:
                    raise ValueError(f"{path}: {error}") from None

    for override in overrides:
        apply_override(config, override)

    return config


def config_files() -> dict[str, pathlib.Path]:
    """Returns each shipped config by its short name, e.g. ijepa/cifar10_IJEPA."""

    package = pathlib.Path(__file__).parent
    return {f"{path.parts[-3]}/{path.stem}": path for path in sorted(package.glob("variants/*/configs/*.yaml"))}


def sweep_files() -> dict[str, pathlib.Path]:
    """Returns each shipped sweep grid by its short name, e.g. ijepa/sweeps/cifar10_lr_regularizer."""

    package = pathlib.Path(__file__).parent
    return {f"{path.parts[-3]}/sweeps/{path.stem}": path for path in sorted(package.glob("variants/*/sweeps/*.yaml"))}


def config_file(path: str) -> pathlib.Path:
    """Returns the file at path, or the shipped config path names when there is no such file.

    Raises:
        FileNotFoundError: if there is neither.
    """

    if pathlib.Path(path).is_file():
        return pathlib.Path(path)
    shipped = config_files().get(path)
    if shipped is None:
        raise FileNotFoundError(
            f"{path} is neither a file nor the name of a shipped config. `jepa-playground config` lists the names."
        )
    return shipped


@contextlib.contextmanager
def outside_code(key: str, name: str) -> Iterator[None]:
    """Raises an error that came through a user's own code as an OutsideError, which names the last line of it.

    Any other error is left as it is, such as one the package raises to refuse a setting.

    Args:
        key: the config key that names the code.
        name: its value.
    """

    try:
        yield
    except Exception as error:
        not_theirs = (str(pathlib.Path(__file__).parent) + os.sep, *LIBRARIES, "<frozen ")
        theirs = [
            frame for frame in traceback.extract_tb(error.__traceback__) if not frame.filename.startswith(not_theirs)
        ]
        if not theirs:
            raise
        line = f"{theirs[-1].filename}:{theirs[-1].lineno}"
        raise OutsideError(f"{key} is {name!r}, whose code raised {type(error).__name__} at {line}: {error}") from error


def import_outside(module: str, key: str, name: str, hint: str) -> types.ModuleType:
    """Imports a module from outside the package, found from the directory the command runs in.

    Args:
        key: the config key whose value names the module.
        name: that value.
        hint: what the key can be set to, which ends the error.

    Raises:
        ValueError: if there is no such module.
        OutsideError: if its code raises an error.
    """

    if module.startswith("."):
        raise ValueError(f"{key} is {name!r}, which starts with a dot. {hint}")
    try:
        with outside_code(key, name):
            return importlib.import_module(module)
    except ModuleNotFoundError as error:
        if error.name is None or not f"{module}.".startswith(f"{error.name}."):
            raise
        raise ValueError(f"{key} is {name!r}, and there is no module named {error.name!r}. {hint}") from None


@functools.cache
def shipped_configs() -> dict[str, tuple[str, dict[str, Any]]]:
    """Returns {variant: (path, config)} for the first config shipped for each variant, by path."""

    package = pathlib.Path(__file__).parent
    shipped: dict[str, tuple[str, dict[str, Any]]] = {}
    for path in config_files().values():
        with open(path) as file:
            config = yaml.load(file, Loader)
        shipped.setdefault(config["variant"], (path.relative_to(package.parent).as_posix(), config))
    return shipped


def _own_settings(config: dict[str, Any]) -> dict[str, tuple[Any, bool]]:
    """Returns `components.own_settings` without the keys that the shipped config of config's variant has."""

    from jepa_playground import components, variants  # they import this module

    if "." in str(config.get("variant")):
        variants.method(config)  # the train module of a method of your own may register parts
    _, shipped = shipped_configs().get(str(config.get("variant")), ("", {}))
    own = components.own_settings(config)
    return {key: setting for key, setting in own.items() if key not in flatten(shipped)}


def _known(section: Iterable[Any], parent: str, own: Iterable[str]) -> str:
    """Returns the names a key under parent can have: those in section and those of the own settings, for an error."""

    names = {name for start, _, name in (key.rpartition(".") for key in own) if start == parent}
    return ", ".join(sorted(names.union(map(str, section))))


def _fit(config: dict[str, Any], shipped: dict[str, Any], own: dict[str, tuple[Any, bool]], prefix: str = "") -> None:
    """Converts each value of config, in place, to the type it has in shipped or own, as an override of it would be."""

    for name, value in config.items():
        key = f"{prefix}{name}"
        if key in OPEN_SECTIONS:
            continue
        if key in own:
            default, nullable = own[key]
            config[name] = _convert(key, default, value, None, BY_DEFAULT, nullable)
            continue
        if name not in shipped:
            where = f"under {prefix[:-1]}" if prefix else "at the top level"
            raise ValueError(f"Unknown config key {key}. Keys {where}: {_known(shipped, prefix[:-1], own)}.")
        if key == "views" and isinstance(value, dict) and value.get("type") not in (None, shipped[name]["type"]):
            continue
        if isinstance(value, dict) and isinstance(shipped[name], dict):
            _fit(value, shipped[name], own, f"{key}.")
        else:
            config[name] = _convert(key, shipped[name], value, None)
    missing = [f"{prefix}{name}" for name in shipped if name not in config]
    if missing:
        raise ValueError(f"Missing config key{'s' * (len(missing) > 1)} {', '.join(missing)}.")


def apply_override(config: dict[str, Any], override: str) -> None:
    """Sets the value named by one `dotted.key=value` override in config, in place."""

    key, equals, text = override.partition("=")
    names = key.split(".")
    if not equals or "" in names:
        raise ValueError(f"Override {override!r} is not of the form section.key=value, e.g. optimization.lr=3e-4.")

    own = _own_settings(config)
    section = config
    for depth, name in enumerate(names):
        if name not in section:
            if key in own:
                break
            parent = ".".join(names[:depth])
            where = f"under {parent}" if depth else "at the top level"
            message = f"Unknown config key {key}. Keys {where}: {_known(section, parent, own)}."
            if names[0] == "views":
                message += " To set one that views.type has a default for, add it to the config file."
            raise ValueError(message)
        if depth == len(names) - 1:
            break
        if not isinstance(section[name], dict):
            parent = ".".join(names[: depth + 1])
            raise ValueError(f"Unknown config key {key}: {parent} is a value ({section[name]!r}), not a section.")
        section = section[name]

    existing, nullable = own.get(key) or (section[names[-1]], False)
    if isinstance(existing, dict):
        keys = ", ".join(f"{key}.{name}" for name in sorted(map(str, existing)))
        raise ValueError(f"{key} is a section, not a value. Override its keys one at a time: {keys}.")

    section[names[-1]] = _parse(key, existing, text, BY_DEFAULT if key in own else IN_CONFIG, nullable)


def _parse(key: str, existing: Any, text: str, source: str = IN_CONFIG, nullable: bool = False) -> Any:
    """Returns text read as YAML and converted to existing's type, or raises ValueError if it does not fit."""

    try:
        value = yaml.load(text, Loader)
    except yaml.YAMLError as error:
        raise ValueError(f"The value of {key} ({text!r}) is not valid YAML: {' '.join(str(error).split())}") from None
    return _convert(key, existing, value, text, source, nullable)


def _convert(
    key: str, existing: Any, value: Any, text: str | None, source: str = IN_CONFIG, nullable: bool = False
) -> Any:
    """Returns value converted to existing's type, or raises ValueError if it does not fit.

    Args:
        existing: the value to replace, or the type itself for a setting that has none yet.
        text: the value as typed on the command line, for the hint to quote a string; None for a list item.
        source: where existing comes from, for the error. A list that is a default may be replaced by one of any
            length.
        nullable: whether null fits whatever existing is.
    """

    if value is None and nullable:
        return value
    if value is None and not isinstance(existing, type):
        if existing is not None and key.rpartition(".")[2] not in NULL_TYPES:
            raise ValueError(f"{key} is {existing!r} {source}, so it cannot be set to null.")
        return value
    if existing is None or isinstance(existing, type):
        declared = existing or NULL_TYPES.get(key.rpartition(".")[2])
        if declared is None:
            return value
        try:
            return _convert(key, declared(), value, text)
        except ValueError:
            taken = f"{declared.__name__} values" + (" or null" if existing is None else "")
            raise ValueError(
                f"{key} takes {taken}, so it cannot be set to {value!r} ({type(value).__name__})."
            ) from None

    if isinstance(existing, tuple) and existing:
        if isinstance(value, str) and "," in value:
            return tuple(_parse(key, existing[0], item) for item in value.split(","))
        items = value if isinstance(value, list) else [value]
        return tuple(_convert(f"{key}[{index}]", existing[0], item, None) for index, item in enumerate(items))

    # bool subclasses int, so it is tested first: true must never become 1, nor 1 become true.
    if isinstance(existing, bool) or isinstance(value, bool):
        if isinstance(existing, bool) and isinstance(value, bool):
            return value
        raise _type_error(key, existing, value, text, source)

    if isinstance(existing, int | float):
        if isinstance(existing, float) and isinstance(value, int | float):
            return float(value)
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        raise _type_error(key, existing, value, text, source)

    if type(value) is not type(existing):
        raise _type_error(key, existing, value, text, source)
    if isinstance(existing, list) and existing:
        if source == BY_DEFAULT and len(set(map(type, existing))) > 1:
            return value
        if source == IN_CONFIG and len(value) != len(existing) and key.rpartition(".")[2] not in ANY_LENGTH:
            raise ValueError(
                f"{key} is {existing!r} {source}, so it takes {len(existing)} items, not {len(value)}: {value!r}."
            )
        return [
            _convert(f"{key}[{index}]", existing[min(index, len(existing) - 1)], item, None, source)
            for index, item in enumerate(value)
        ]
    return value


def _type_error(key: str, existing: Any, value: Any, text: str | None, source: str) -> ValueError:
    """Builds the error for a value whose type does not match existing's, which comes from source."""

    message = (
        f"{key} is {existing!r} ({type(existing).__name__}) {source}, "
        f"so it cannot be set to {value!r} ({type(value).__name__})."
    )
    if isinstance(existing, str) and text is not None:
        message += f" To pass it as a string, quote it: {key}=\"'{text}'\""
    return ValueError(message)
