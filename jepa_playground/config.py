"""Read a YAML config and apply `dotted.key=value` overrides from the command line.

Example:
    python -m jepa_playground.variants.ijepa.train <config.yaml> optimization.lr=3e-4 data.fake_data=true
"""

import re
from collections.abc import Sequence
from typing import Any

import yaml

# the settings a resumed run may change, as none can change a result.
# a different data.num_workers would change the random streams, so it is not here.
RESUME_MAY_CHANGE = {"run.resume", "run.dir", "data.data_dir", "logging.log_every"}

# the type of each setting that may be null, by its last name, as a null in the config cannot show it.
NULL_TYPES: dict[str, type] = {
    "max_steps": int,
    "media_every": int,
    "knn_every": int,
    "grad_clip": float,
    "pretrain_checkpoint": str,
    "encoder_checkpoint": str,
}

# lists with one item per kind of mask, so any length; every other list, such as a range, keeps its length.
ANY_LENGTH = {"num_blocks", "spatial_scales"}


class Loader(yaml.SafeLoader):
    """A safe YAML loader that reads 3e-4 and 1.0e5 as floats, as YAML 1.2 does, not as strings."""


# YAML 1.1, which PyYAML follows, wants a dot and a signed exponent, as in 3.0e-4.
Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9_]+)[eE][-+]?[0-9]+$"),
    list("-+0123456789."),
)


def experiment_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Returns config without `run` and the rest of RESUME_MAY_CHANGE: what the seeds of one experiment share."""

    return {
        section: {name: setting for name, setting in value.items() if f"{section}.{name}" not in RESUME_MAY_CHANGE}
        if isinstance(value, dict)
        else value
        for section, value in config.items()
        if section != "run"
    }


def load_config(path: str, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """Reads a YAML config into nested dicts, then applies each override in order.

    An override is `dotted.key=value`. The key must already be in the config and name a value, not a
    section. The value is read as YAML, as the file is, and must have the existing value's type, except:
    an existing null takes a value of the type NULL_TYPES gives its last name, or any value if it gives
    none; null is accepted for any key; an int is accepted for a float; a float with no fractional
    part is accepted for an int. A bool never stands in for a number, or a number for a bool. A list
    keeps its length, unless its last name is in ANY_LENGTH, and each item is checked the same way.

    Example:
        >>> config = load_config("cifar10_IJEPA.yaml", ["optimization.lr=3e-4", "data.fake_data=true"])
        >>> config["optimization"]["lr"]
        0.0003

    Args:
        path: Path to a .yaml file whose top level is a mapping.
        overrides: Strings of the form `section.key=value`, e.g. `phases.pretrain.max_steps=100`. A later
            override of the same key wins.

    Returns:
        The config as nested dicts, e.g. config["optimization"]["lr"]. Each call returns a new dict.

    Raises:
        FileNotFoundError: if path does not exist.
        ValueError: if the file's top level is not a mapping, or an override is malformed, names a key
            the config does not have, names a whole section, or gives a value of the wrong type.
    """

    with open(path) as file:
        config = yaml.load(file, Loader)

    if not isinstance(config, dict):
        found = "nothing" if config is None else f"a {type(config).__name__}"
        raise ValueError(f"{path} must hold a mapping of config keys at its top level, but it holds {found}.")

    for override in overrides:
        apply_override(config, override)

    return config


def apply_override(config: dict[str, Any], override: str) -> None:
    """Sets the value named by one `dotted.key=value` override in config, in place."""

    key, equals, text = override.partition("=")
    names = key.split(".")
    if not equals or "" in names:
        raise ValueError(f"Override {override!r} is not of the form section.key=value, e.g. optimization.lr=3e-4.")

    section = config
    for depth, name in enumerate(names):
        if name not in section:
            where = f"under {'.'.join(names[:depth])}" if depth else "at the top level"
            raise ValueError(f"Unknown config key {key}. Keys {where}: {', '.join(sorted(map(str, section)))}.")
        if depth == len(names) - 1:
            break
        if not isinstance(section[name], dict):
            parent = ".".join(names[: depth + 1])
            raise ValueError(f"Unknown config key {key}: {parent} is a value ({section[name]!r}), not a section.")
        section = section[name]

    existing = section[names[-1]]
    if isinstance(existing, dict):
        keys = ", ".join(f"{key}.{name}" for name in sorted(map(str, existing)))
        raise ValueError(f"{key} is a section, not a value. Override its keys one at a time: {keys}.")

    section[names[-1]] = _parse(key, existing, text)


def _parse(key: str, existing: Any, text: str) -> Any:
    """Returns text read as YAML and converted to existing's type, or raises ValueError if it does not fit."""

    try:
        value = yaml.load(text, Loader)
    except yaml.YAMLError as error:
        raise ValueError(f"The value of {key} ({text!r}) is not valid YAML: {' '.join(str(error).split())}") from None
    return _convert(key, existing, value, text)


def _convert(key: str, existing: Any, value: Any, text: str | None) -> Any:
    """Returns value converted to existing's type, or raises ValueError if it does not fit.

    Args:
        text: the value as typed on the command line, for the hint to quote a string; None for a list item.
    """

    if value is None:
        return value
    if existing is None:
        declared = NULL_TYPES.get(key.rpartition(".")[2])
        if declared is None:
            return value
        try:
            return _convert(key, declared(), value, text)
        except ValueError:
            found = f"{value!r} ({type(value).__name__})"
            raise ValueError(
                f"{key} takes {declared.__name__} values or null, so it cannot be set to {found}."
            ) from None

    # bool subclasses int, so it is tested first: true must never become 1, nor 1 become true.
    if isinstance(existing, bool) or isinstance(value, bool):
        if isinstance(existing, bool) and isinstance(value, bool):
            return value
        raise _type_error(key, existing, value, text)

    if isinstance(existing, int | float):
        if isinstance(existing, float) and isinstance(value, int | float):
            return float(value)
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        raise _type_error(key, existing, value, text)

    if type(value) is not type(existing):
        raise _type_error(key, existing, value, text)
    if isinstance(existing, list) and existing:
        if len(value) != len(existing) and key.rpartition(".")[2] not in ANY_LENGTH:
            raise ValueError(
                f"{key} is {existing!r} in the config, so it takes {len(existing)} items, not {len(value)}: {value!r}."
            )
        # every list in a config holds items of one type, so a longer list is checked against the last item.
        return [
            _convert(f"{key}[{index}]", existing[min(index, len(existing) - 1)], item, None)
            for index, item in enumerate(value)
        ]
    return value


def _type_error(key: str, existing: Any, value: Any, text: str | None) -> ValueError:
    """Builds the error for a value whose type does not match the config's."""

    message = (
        f"{key} is {existing!r} ({type(existing).__name__}) in the config, "
        f"so it cannot be set to {value!r} ({type(value).__name__})."
    )
    if isinstance(existing, str) and text is not None:
        message += f" To pass it as a string, quote it: {key}=\"'{text}'\""
    return ValueError(message)
