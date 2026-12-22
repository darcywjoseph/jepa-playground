"""The jepa-playground command: config, collect, convert, train, eval, bench, bench-env, results and view."""

import argparse
import importlib
import importlib.metadata
import os
import pathlib
import sys

COMMANDS = {
    "config": "list the shipped configs, or print one",
    "collect": "play episodes of an environment into a Lance dataset",
    "convert": "turn an HDF5 episode file into a Lance dataset",
    "train": "train the method the config's variant key names",
    "eval": "evaluate a run: probes, planning, rollouts, latent analysis",
    "bench": "time the model step and the data loader",
    "bench-env": "time environment steps, with and without rendering",
    "results": "print the table of result files",
    "view": "open the web viewer on a directory of runs",
}
MODULES = {
    "collect": "jepa_playground.data.collect",
    "convert": "jepa_playground.data.convert",
    "train": "jepa_playground.training",
    "eval": "jepa_playground.eval.__main__",
    "bench": "jepa_playground.bench",
    "bench-env": "jepa_playground.envs.bench",
    "results": "jepa_playground.results",
    "view": "jepa_playground.viewer.server",
}

CONFIGS = pathlib.Path(__file__).parent / "variants"


def shipped_configs() -> dict[str, pathlib.Path]:
    """Returns each shipped config by its short name, e.g. ijepa/cifar10_IJEPA."""

    return {f"{path.parts[-3]}/{path.stem}": path for path in sorted(CONFIGS.glob("*/configs/*.yaml"))}


def config_main(prog: str, args: list[str]) -> None:
    """Prints the names of the shipped configs, or the YAML of the one named."""

    configs = shipped_configs()
    parser = argparse.ArgumentParser(prog=prog, description="Lists the shipped configs, or prints the one named.")
    parser.add_argument("name", nargs="?", help="a config name from the list, e.g. ijepa/cifar10_IJEPA")
    parsed = parser.parse_args(args)
    if parsed.name is None:
        print("\n".join(configs))
    elif parsed.name in configs:
        print(configs[parsed.name].read_text(), end="")
    else:
        parser.error(f"no shipped config named {parsed.name!r}. Choose one of: {', '.join(configs)}.")


def main(argv: list[str] | None = None) -> None:
    """Runs the subcommand's main() with the rest of the command line."""

    width = max(map(len, COMMANDS)) + 2
    parser = argparse.ArgumentParser(
        prog="jepa-playground",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(f"  {name:<{width}}{text}" for name, text in COMMANDS.items()),
    )
    parser.add_argument("--version", action="version", version=importlib.metadata.version("jepa-playground"))
    parser.add_argument("command", choices=COMMANDS, metavar="command", help="one of the commands below")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="the subcommand's arguments; see <command> --help")
    parsed = parser.parse_args(argv)

    # as `python -m` does, so a config's variant can name a method in the working directory.
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    prog = f"jepa-playground {parsed.command}"
    if parsed.command == "config":
        config_main(prog, parsed.args)
        return
    run = importlib.import_module(MODULES[parsed.command]).main
    # each main() reads sys.argv, so hand it the subcommand's arguments.
    sys.argv = [prog, *parsed.args]
    run()
