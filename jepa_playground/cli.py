"""The commands: config, parts, collect, convert, new, train, sweep, import, eval, bench, bench-env, results, view."""

import argparse
import importlib
import importlib.metadata
import os
import sys

from jepa_playground.config import config_files, sweep_files

# each command's line of help and the module whose main() runs it.
COMMANDS = {
    "config": ("list the shipped configs and sweep grids, or print one", ""),
    "parts": ("list the parts a config can name, or those of one key", "jepa_playground.parts"),
    "collect": ("play episodes of an environment into a Lance dataset", "jepa_playground.collect"),
    "convert": ("turn an HDF5 episode file into a Lance dataset", "jepa_playground.data.convert"),
    "new": ("copy a small JEPA here, to write a method of your own from", "jepa_playground.new"),
    "train": ("train the method the config's variant key names", "jepa_playground.training"),
    "sweep": ("train every combination of a grid of settings and seeds", "jepa_playground.sweep"),
    "import": ("turn published weights into a run, without training", "jepa_playground.import_weights"),
    "eval": ("evaluate a run: probes, planning, rollouts, latent analysis", "jepa_playground.eval.__main__"),
    "bench": ("time the model step, a log step and the data loader", "jepa_playground.bench"),
    "bench-env": ("time environment steps, with and without rendering", "jepa_playground.envs.bench"),
    "results": ("print the table of result files, or compare two planning results", "jepa_playground.results"),
    "view": ("open the web viewer on a directory of runs", "jepa_playground.viewer.server"),
}


def config_main(prog: str, args: list[str]) -> None:
    """Prints the names of the shipped configs and sweep grids, or the YAML of the one named."""

    configs = {**config_files(), **sweep_files()}
    parser = argparse.ArgumentParser(prog=prog, description="Lists the shipped configs and sweep grids, or prints one.")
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
        epilog="\n".join(f"  {name:<{width}}{text}" for name, (text, _) in COMMANDS.items()),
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
    run = importlib.import_module(COMMANDS[parsed.command][1]).main
    # each main() reads sys.argv, so hand it the subcommand's arguments.
    sys.argv = [prog, *parsed.args]
    run()


if __name__ == "__main__":
    main()
