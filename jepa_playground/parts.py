"""List the parts a config can name, under the key that picks them, with what each does.

Usage:
    jepa-playground parts
    jepa-playground parts views

A key is followed by the methods whose config has it. Datasets and augmentations are not here: an unknown name of one
is refused with the names there are.
"""

import argparse
import copy
import functools
import inspect
import textwrap
from collections.abc import Mapping, Sequence
from typing import Any

from jepa_playground import components, variants
from jepa_playground.config import apply_override, shipped_configs
from jepa_playground.planners import PLANNERS

# a setting of an evaluation, not a key of a config.
PLANNER = "planner"
WIDTH = 100
NOTE = (
    'A part is "for" the methods that take it with their other settings as shipped, and may work for more once those '
    'change. One without a "for" works for every method its key names.'
)
REGISTRIES: dict[str, Mapping[str, Any]] = {**components.REGISTRIES, PLANNER: PLANNERS}


def contract(key: str, name: str) -> str:
    """Returns one line on the part called name: its summary, or the first line of its docstring. "" without either."""

    part = REGISTRIES[key][name]
    if part is None:
        return f"Leaves the {key.rpartition('.')[2]} out."
    documented = isinstance(part, type) or inspect.isfunction(part)
    text = part.__doc__ if documented else getattr(part, "summary", None)
    return (text or "").strip().partition("\n")[0]


@functools.cache
def _configs() -> dict[str, dict[str, Any]]:
    """Returns the config each method ships with, by variant, on fake data so that no check looks for the real."""

    configs = {variant: copy.deepcopy(config) for variant, (_, config) in shipped_configs().items()}
    for config in configs.values():
        if "fake_data" in config["data"]:
            config["data"]["fake_data"] = True
        # the checks try a batch, and a small one is refused for the same reasons.
        for section in (config["data"], *config.get("phases", {}).values()):
            if "batch_size" in section:
                section["batch_size"] = 2
    return configs


def methods(key: str) -> list[str]:
    """Returns the methods whose config has key or, for the planner, those that make a world model to plan with."""

    if key == PLANNER:
        return [name for name, config in _configs().items() if variants.method(config).load_world_model is not None]
    section, name = key.split(".")
    return [variant for variant, config in _configs().items() if name in config.get(section, {})]


def needs(variant: str, key: str, name: str) -> dict[str, Sequence[Any]] | None:
    """Returns what has to change in the config the method ships with before the checks of a run let it have the part.

    Returns:
        The values that will do, by config key: empty if it takes the part as shipped, None if no refusal says what
        would help.
    """

    changes: dict[str, Sequence[Any]] = {}
    if key == PLANNER:
        return changes
    config = copy.deepcopy(_configs()[variant])
    section, setting = key.split(".")
    if key == "views.type":
        # a view maker has settings of its own: those of a config that ships it.
        shipped = {other["views"]["type"]: other["views"] for other in _configs().values()}
        config["views"] = copy.deepcopy(shipped.get(name, {"type": name}))
    config[section][setting] = name
    while True:
        try:
            components.check(config, [f"{key}={name}"])
            variants.method(config).check(config)
            return changes
        except components.NeedsSetting as error:
            if error.key == key or error.key in changes:
                return None
            changes[error.key] = error.choices
            apply_override(config, f"{error.key}={error.choices[0]}")
        except ValueError:
            return None


def takers(key: str, name: str) -> str:
    """Returns the methods that take the part as shipped, then those that need a change, with the change."""

    groups: dict[str, list[str]] = {"": []}
    for variant in methods(key):
        changes = needs(variant, key, name)
        if changes is not None:
            wanted = ", and ".join(f"{other} is {' or '.join(map(str, some))}" for other, some in changes.items())
            groups.setdefault(wanted and f" once {wanted}", []).append(variant)
    if groups[""] == methods(key):
        return "all"
    return "; ".join(", ".join(some) + change for change, some in groups.items() if some) or "none"


def describe(key: str) -> list[str]:
    """Returns the lines of one registry: its key and methods, then what each part does and who takes it."""

    having = methods(key)
    taking = {name: takers(key, name) for name in REGISTRIES[key]}
    where = "a setting of jepa-playground eval <run> plan, for" if key == PLANNER else "in the config of"
    lines = [f"{key}, {where} {', '.join(having)}"]
    column = max(map(len, taking)) + 4
    wrap = functools.partial(textwrap.wrap, width=WIDTH, subsequent_indent=" " * column, break_on_hyphens=False)
    for name, some in taking.items():
        lines += wrap(contract(key, name), initial_indent=f"  {name}".ljust(column)) or [f"  {name}"]
        if set(taking.values()) != {"all"}:
            lines += wrap(f"for {some}", initial_indent=" " * column)
    if key in components.TAKES_OUTSIDE:
        lines.append("  or a class of your own, as module.Class from the directory you run in")
        lines.append("  Each has settings of its own, so change it in a config file, not on the command line.")
    return lines


def main() -> None:
    """Prints every registry, or those whose key the command line names."""

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", nargs="?", help="a key or one word of it, e.g. loss.target, target or loss")
    name = parser.parse_args().name
    keys = [key for key in REGISTRIES if name in (None, key, *key.split("."))]
    if not keys:
        parser.error(f"no config key named {name!r} picks a part. Choose one of: {', '.join(REGISTRIES)}.")
    print("\n\n".join([textwrap.fill(NOTE, WIDTH), *("\n".join(describe(key)) for key in keys)]))


if __name__ == "__main__":
    main()
