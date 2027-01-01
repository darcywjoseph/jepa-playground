"""Writes the page of each method: its handwritten part, then what the code and the README's table of methods say.

Usage, from the repo root:
    uv run python tools/docs/gen_methods.py
"""

import pathlib
import re
import sys
from collections.abc import Sequence
from typing import Any

from jepa_playground import components, parts, planning, variants
from jepa_playground.config import config_files, flatten, load_config
from jepa_playground.eval.__main__ import DEFAULT_TASK
from jepa_playground.eval.world import WORLD_TASKS

TOOLS = pathlib.Path(__file__).resolve().parent
REPO = TOOLS.parent.parent
SOURCE = TOOLS / "fragments" / "methods"
OUT = REPO / "docs" / "methods"
README = REPO / "README.md"

# | I-JEPA | [Assran et al., 2023](https://...) | what it trains on | `ijepa/cifar10_IJEPA` |
README_ROW = re.compile(r"^\| (?P<title>[^|]+) \| (?P<paper>\[[^|]+\]\(\S+\)) \| [^|]+ \| `(?P<config>[^`|]+)`", re.M)
DIFFERENCES = re.compile(
    r"^Differences from the official code(?: \((?P<url>\S+)\))?:\n(?P<items>(?:[ \t]*\S.*(?:\n|$))+)", re.M
)


def shipped() -> dict[str, dict[str, dict[str, Any]]]:
    """Returns every shipped config by the variant it trains and then by its name."""

    found: dict[str, dict[str, dict[str, Any]]] = {}
    for name in config_files():
        config = load_config(name)
        found.setdefault(config["variant"], {})[name] = config
    return found


def code(words: Sequence[Any]) -> str:
    return ", ".join(f"`{word}`" for word in words)


def listed(words: Sequence[Any], last: str = "and") -> str:
    """Returns words in code font as one list: `a`, `b` and `c`."""

    return f" {last} ".join(filter(None, [code(words[:-1]), code(words[-1:])]))


def sentence(text: str, config: dict[str, Any]) -> str:
    """Returns a comment of the code as a sentence, with each config key and the value given to it in code font."""

    keys = "|".join(re.escape(key) for key in sorted(flatten(config), key=len, reverse=True) if "." in key)
    text = re.sub(rf"\b(?:{keys})\b(?:=[\w-]+)?", lambda match: f"`{match[0]}`", text)
    return text[0].upper() + text[1:].rstrip(".") + "."


def commands(configs: dict[str, dict[str, Any]]) -> str:
    """Returns the train and eval command of each config, under the line its YAML file opens with."""

    method = variants.method(next(iter(configs.values())))
    task = DEFAULT_TASK if method.load_world_model is None else "plan"
    page = ["## Train and evaluate"]
    for name, config in configs.items():
        about = config_files()[name].read_text().partition("\n")[0].removeprefix("# ")
        run = config["run"]
        lines = [f"jepa-playground train {name}", f"jepa-playground eval {run['dir']}/{run['name']} {task}"]
        page += [sentence(about, config), "\n".join(["```bash", *lines, "```"])]
    guide = "[Evaluate and compare runs](../guides/evaluate.md)"
    if method.load_world_model is None:
        page.append(f"For the settings of the probes, read {guide}.")
    else:
        default = planning.SETTINGS["planner"]
        planners = [name for name in parts.REGISTRIES[parts.PLANNER] if name != default]
        others = [name for name in WORLD_TASKS if name != task]
        page.append(
            f"`plan` searches with `planner={default}`. The other planners are {listed(planners)}. "
            f"In place of `plan`, `eval` also takes {listed(others, 'or')}. For the settings of each, read {guide}."
        )
    return "\n\n".join(page)


def choices(variant: str, key: str) -> str:
    """Returns the choices of key that parts.needs gives the method, those that need another setting after it."""

    groups: dict[str, list[str]] = {"": []}
    for name in parts.REGISTRIES[key]:
        changes = parts.needs(variant, key, name)
        if changes is not None:
            wanted = " and ".join(
                " or ".join([f"`{other}={some[0]}`", *(f"`{value}`" for value in some[1:])])
                for other, some in changes.items()
            )
            groups.setdefault(wanted, []).append(name)
    cells = [f"With {wanted}: {code(some)}" if wanted else code(some) for wanted, some in groups.items() if some]
    return ". ".join(cells)


def parts_table(variant: str, configs: dict[str, dict[str, Any]]) -> str:
    """Returns the table of the keys that pick a part of the method, with the shipped part and all it takes."""

    keys = [key for key in components.REGISTRIES if variant in parts.methods(key)]
    rows = ["| Config key | Shipped | Choices |", "| --- | --- | --- |"]
    for key in keys:
        used = dict.fromkeys(flatten(config)[key] for config in configs.values())
        rows.append(f"| `{key}` | {code(list(used))} | {choices(variant, key)} |")
    page = [
        "## Parts",
        'A choice after "With" needs that setting changed too. '
        "For what each one does, read [Parts](../reference/parts.md).",
        "\n".join(rows),
    ]
    page += [
        f"`{key}` also takes a class of your own, as `module.Class`. Each choice has settings of its own, so change it "
        "in a config file, not on the command line."
        for key in keys
        if key in components.TAKES_OUTSIDE
    ]
    return "\n\n".join(page)


def differences(configs: dict[str, dict[str, Any]]) -> str | None:
    """Returns the differences that the docstring of the train module lists, or None if it has no such list."""

    config = next(iter(configs.values()))
    docstring = sys.modules[variants.method(config).train.__module__].__doc__ or ""
    found = DIFFERENCES.search(docstring)
    if found is None:
        return None
    items = [" ".join(item.split()) for item in re.split(r"^\s*- ", found["items"], flags=re.M)[1:]]
    page = ["## Differences from the official code"]
    if found["url"]:
        page.append(f"The official code is [{found['url']}](https://{found['url']}).")
    return "\n\n".join([*page, "\n".join(f"- {sentence(item, config)}" for item in items)])


def config_links(configs: dict[str, dict[str, Any]]) -> str:
    """Returns a link to each config on the page that prints them, whose headings are the configs' names."""

    anchors = {name: re.sub(r"[^\w-]", "", name).lower() for name in configs}
    links = [f"- [`{name}`](../reference/configs.md#{anchor})" for name, anchor in anchors.items()]
    return "\n\n".join(["## Shipped configs", "\n".join(links)])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configs = shipped()
    rows = {load_config(row["config"])["variant"]: row for row in README_ROW.finditer(README.read_text())}
    if rows.keys() != configs.keys():
        raise SystemExit(f"README.md lists the methods {sorted(rows)}, but configs are shipped for {sorted(configs)}.")
    for variant, row in rows.items():
        page = pathlib.Path(variant.replace("_", "-")).with_suffix(".md")
        mine = configs[variant]
        sections = [
            f"# {row['title']}",
            f"Paper: {row['paper']}",
            (SOURCE / page).read_text().strip(),
            commands(mine),
            parts_table(variant, mine),
            differences(mine),
            config_links(mine),
        ]
        (OUT / page).write_text("\n\n".join(filter(None, sections)) + "\n")
        print(f"wrote {OUT / page}")


if __name__ == "__main__":
    main()
