"""Turns weights that the authors of a method publish into a run that eval, results and view read as a finished one."""

import argparse
import json
import pathlib

from jepa_playground import run, training, variants
from jepa_playground.config import load_config


def main() -> None:
    """Imports the weights in a folder into the run directory of a config, or stops with one line if they do not fit."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="a YAML config file, or the name of a shipped config, e.g. lewm/pusht_LeWM")
    parser.add_argument(
        "folder", type=pathlib.Path, help="the folder with the authors' weights.pt, e.g. downloads/lewm-pusht"
    )
    parser.add_argument(
        "overrides", nargs="*", help="config values to replace, as section.key=value, e.g. run.name=lewm_published"
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config, args.overrides)
        import_weights = variants.method(config).import_weights
        if import_weights is None:
            raise ValueError(f"variant {config['variant']!r} has no import_weights, so there is nothing to import.")
        training.resolve(config)
        training.check(config, args.overrides)
        weights = import_weights(config, args.folder)
        # keeps results from averaging the import with a run trained on the same settings.
        config["imported_from"] = args.folder.resolve().name
        _, _, path = training.start(config)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    meta = json.loads((path / "meta.json").read_text())
    # whoever trained the weights did not hold out the episodes that eval does.
    run.write_text(path / "meta.json", json.dumps({**meta, "trained_on_held_out_episodes": True}, indent=2) + "\n")
    # published weights do not say their epoch. Batch norm counts the steps.
    step = next((int(count) for name, count in weights.items() if name.endswith("num_batches_tracked")), None)
    run.save_checkpoint(path, {"model": weights, "epoch": None, "step": step, "config": config})
    print(f"saved {path / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
