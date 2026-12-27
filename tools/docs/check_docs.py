"""Checks the commands, config names, overrides and YAML that the docs pages show against the code."""

import pathlib
import re
import shlex
import sys

import yaml

from jepa_playground import cli, components
from jepa_playground.config import Loader, config_files, load_config, sweep_files

DOCS = pathlib.Path(__file__).resolve().parent.parent.parent / "docs"
FENCE = re.compile(r"^```(\w*)\n(.*?)^```", re.M | re.S)
SHIPPED = {**config_files(), **sweep_files()}
# a config a page tells the reader to make first, by the shipped config it is a copy of.
COPIES = re.compile(r"jepa-playground config (\S+) > (\S+)")


def check_command(line: str, copies: dict[str, str]) -> str | None:
    """Returns what is wrong with one `jepa-playground ...` line, or None."""

    words = shlex.split(line.split("  #")[0].split(" > ")[0])[1:]
    if not words or words[0].startswith("-"):
        return None
    command, rest = words[0], words[1:]
    if command not in cli.COMMANDS:
        return f"no command named {command!r}"
    if command in ("config", "sweep") and rest and "/" in rest[0] and rest[0] not in SHIPPED:
        return f"no shipped config named {rest[0]!r}"
    if command == "train" and rest:
        name = copies.get(rest[0], rest[0])
        if name not in SHIPPED:
            return None if name.endswith((".yaml", ".yml")) else f"no shipped config named {name!r}"
        try:
            overrides = [word for word in rest[1:] if "=" in word]
            components.check(load_config(name, overrides), overrides)
        except (ValueError, KeyError) as error:
            return f"{type(error).__name__}: {error}"
    return None


def main() -> None:
    problems = []
    for page in sorted(DOCS.rglob("*.md")):
        text = page.read_text()
        copies = {copy: name for name, copy in COPIES.findall(text)}
        for language, body in FENCE.findall(text):
            start = text.count("\n", 0, text.index(body)) + 1
            if language == "yaml":
                try:
                    yaml.load(body, Loader)
                except yaml.YAMLError as error:
                    problems.append(f"{page.relative_to(DOCS)}:{start}: YAML does not load: {error}")
            if language != "bash":
                continue
            joined = body.replace("\\\n", " ")
            for offset, line in enumerate(joined.splitlines()):
                if line.startswith("jepa-playground "):
                    wrong = check_command(line, copies)
                    if wrong:
                        problems.append(f"{page.relative_to(DOCS)}:{start + offset}: {wrong}\n    {line}")
    print("\n".join(problems) or "every command, config name, override and YAML block checks out")
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
