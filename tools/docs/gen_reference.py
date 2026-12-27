"""Writes the reference pages of the docs site from the code: commands, parts, shipped configs and result files."""

import json
import os
import pathlib
import subprocess
import sys

from jepa_playground import cli, parts, run
from jepa_playground.config import config_files, sweep_files

TOOLS = pathlib.Path(__file__).resolve().parent
REPO = TOOLS.parent.parent
OUT = REPO / "docs" / "reference"
# a finished run on the machine that regenerates the page; runs/ is not in the repository.
EXAMPLE_RESULT = REPO / "runs" / "ijepa_cifar10_s0" / "result-knn.json"


def printed(*arguments: str) -> str:
    """Returns what `jepa-playground <arguments>` prints, at 100 columns."""

    done = subprocess.run(
        [sys.executable, "-m", "jepa_playground.cli", *arguments],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "COLUMNS": "100", "NO_COLOR": "1"},
    )
    return done.stdout.replace("usage: cli.py", "usage: jepa-playground").rstrip()


def block(text: str, language: str = "text") -> str:
    return f"```{language}\n{text}\n```\n"


def commands() -> str:
    page = ["# Commands\n", block(printed("--help"))]
    for name in cli.COMMANDS:
        page += [f"## {name}\n", block(printed(name, "--help"))]
    return "\n".join(page)


def parts_page() -> str:
    page = ["# Parts\n", parts.NOTE + "\n", "`jepa-playground parts` prints this page.\n"]
    for key in parts.REGISTRIES:
        page += [f"## {key}\n", block("\n".join(parts.describe(key)))]
    return "\n".join(page)


def configs() -> str:
    page = [
        "# Shipped configs\n",
        "`jepa-playground config <name>` prints any of these, to copy and change.\n",
    ]
    for name, path in {**config_files(), **sweep_files()}.items():
        page += [f"## {name}\n", block(path.read_text().rstrip(), "yaml")]
    return "\n".join(page)


def result_files() -> str:
    page = [(TOOLS / "fragments" / "result-files.md").read_text().replace("SCHEMA", run.SCHEMA)]
    if not EXAMPLE_RESULT.exists():
        print(f"no {EXAMPLE_RESULT.relative_to(REPO)}, leaving out the example")
    else:
        result = json.loads(EXAMPLE_RESULT.read_text())
        result["config"] = {"...": "the run's config, in full"}
        page += [
            "## An example\n",
            f"`{EXAMPLE_RESULT.name}` of an I-JEPA run on CIFAR-10:\n",
            block(json.dumps(result, indent=2), "json"),
        ]
    return "\n".join(page)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pages = {"commands": commands(), "parts": parts_page(), "configs": configs(), "result-files": result_files()}
    for name, text in pages.items():
        (OUT / f"{name}.md").write_text(text)
        print(f"wrote {OUT / name}.md")


if __name__ == "__main__":
    main()
