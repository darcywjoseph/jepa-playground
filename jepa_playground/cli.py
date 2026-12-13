"""The jepa-playground command: train, eval, bench, results and view."""

import argparse
import importlib
import importlib.metadata
import sys
from collections.abc import Callable

COMMANDS = {
    "train": "train the method the config's variant key names",
    "eval": "evaluate a run: probes, planning, rollouts, latent analysis",
    "bench": "time the model step and the data loader",
    "results": "print the table of result files",
    "view": "open the web viewer on a directory of runs",
}
MODULES = {
    "eval": "jepa_playground.eval.__main__",
    "bench": "jepa_playground.bench",
    "results": "jepa_playground.results",
    "view": "jepa_playground.viewer.server",
}


def train_main(prog: str, args: list[str]) -> Callable[[], None]:
    """Returns the main() of the train module that registered the config's variant."""

    from jepa_playground import variants
    from jepa_playground.config import load_config

    parser = argparse.ArgumentParser(prog=prog, description="Trains the method the config's variant key names.")
    parser.add_argument("config", help="Path to a YAML config, e.g. one in jepa_playground/variants/*/configs/")
    parser.add_argument(
        "overrides", nargs="*", help="config values to replace, as section.key=value, e.g. optimization.lr=3e-4"
    )
    parsed = parser.parse_args(args)
    try:
        method = variants.method(load_config(parsed.config, parsed.overrides))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    module = sys.modules[method.build.__module__]
    if not hasattr(module, "main"):
        parser.error(f"{module.__name__} has no main(); run it with python -m instead.")
    return module.main


def main(argv: list[str] | None = None) -> None:
    """Runs the subcommand's main() with the rest of the command line."""

    parser = argparse.ArgumentParser(
        prog="jepa-playground",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(f"  {name:<9}{text}" for name, text in COMMANDS.items()),
    )
    parser.add_argument("--version", action="version", version=importlib.metadata.version("jepa-playground"))
    parser.add_argument("command", choices=COMMANDS, metavar="command", help="one of the commands below")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="the subcommand's arguments; see <command> --help")
    parsed = parser.parse_args(argv)

    prog = f"jepa-playground {parsed.command}"
    if parsed.command == "train":
        run = train_main(prog, parsed.args)
    else:
        run = importlib.import_module(MODULES[parsed.command]).main
    # each main() reads sys.argv, so hand it the subcommand's arguments.
    sys.argv = [prog, *parsed.args]
    run()
