"""List the parts a config can name, under the key that picks them, with what each does.

Usage:
    jepa-playground parts
    jepa-playground parts views

A key is followed by the methods whose config has it. If one of them refuses a part, each part has beside it the methods
it is for: those whose checks before a run accept it with every other setting as shipped.
"""

import argparse
import copy
import functools
import inspect
from collections.abc import Mapping
from typing import Any

from jepa_playground import components, variants
from jepa_playground.config import shipped_configs
from jepa_playground.planners import PLANNERS

# a setting of an evaluation, not a key of a config.
PLANNER = "planner"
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
    return configs


def methods(key: str) -> list[str]:
    """Returns the methods whose config has key or, for the planner, those that make a world model to plan with."""

    if key == PLANNER:
        return [name for name, config in _configs().items() if variants.method(config).load_world_model is not None]
    section, name = key.split(".")
    return [variant for variant, config in _configs().items() if name in config.get(section, {})]


def takes(variant: str, key: str, name: str) -> bool:
    """Returns whether the checks before a run let the method have the part in the config it ships with."""

    if key == PLANNER:
        return True
    config = copy.deepcopy(_configs()[variant])
    section, setting = key.split(".")
    if key == "views.type":
        # a view maker has settings of its own: those of a config that ships it.
        shipped = {other["views"]["type"]: other["views"] for other in _configs().values()}
        config["views"] = copy.deepcopy(shipped.get(name, {"type": name}))
    config[section][setting] = name
    try:
        components.check(config)
        variants.method(config).check(config)
    except ValueError:
        return False
    return True


def describe(key: str) -> list[str]:
    """Returns the lines of one registry: its key and methods, then a line for each part."""

    having = methods(key)
    taking = {name: [variant for variant in having if takes(variant, key, name)] for name in REGISTRIES[key]}
    where = "a setting of jepa-playground eval <run> plan, for" if key == PLANNER else "in the config of"
    lines = [f"{key}, {where} {', '.join(having)}"]
    columns = [list(taking)]
    if any(some != having for some in taking.values()):
        columns.append(["for " + ("all" if some == having else ", ".join(some) or "none") for some in taking.values()])
    widths = [max(map(len, column)) for column in columns]
    for name, *rest in zip(*columns, strict=True):
        cells = [cell.ljust(width) for cell, width in zip([name, *rest], widths, strict=True)]
        lines.append("  " + "  ".join([*cells, contract(key, name)]))
    if key in components.TAKES_OUTSIDE:
        lines.append("  or a class of your own, as module.Class from the directory you run in")
    return lines


def main() -> None:
    """Prints every registry, or those whose key the command line names."""

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", nargs="?", help="a key or one word of it, e.g. loss.target, target or loss")
    name = parser.parse_args().name
    keys = [key for key in REGISTRIES if name in (None, key, *key.split("."))]
    if not keys:
        parser.error(f"no config key named {name!r} picks a part. Choose one of: {', '.join(REGISTRIES)}.")
    print("\n\n".join("\n".join(describe(key)) for key in keys))


if __name__ == "__main__":
    main()
