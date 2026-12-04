"""Runs kNN and linear probes on a run's frozen features and writes result-<probe>.json into the run directory.

Usage: python -m jepa_playground.eval <run_dir> [probe=knn,linear] [--device auto|cuda|mps|cpu]
"""

import argparse
import pathlib
from typing import Any

import torch

from jepa_playground import run
from jepa_playground.config import load_config
from jepa_playground.eval import features, probes
from jepa_playground.utils import training_utils

SETTINGS: dict[str, dict[str, Any]] = {
    "knn": {"k": 20, "temperature": 0.07},
    "linear": {
        "lrs": (0.01, 0.03, 0.1, 0.3, 1.0, 3.0),
        "weight_decays": (0.0, 1e-5, 1e-4, 1e-3),
        "epochs": 100,
        "batch_size": 1024,
        "val_fraction": 0.1,
        "seed": 0,
    },
}


def probe(
    name: str,
    train: tuple[torch.Tensor, torch.Tensor],
    test: tuple[torch.Tensor, torch.Tensor],
    num_classes: int,
    device: torch.device,
) -> dict[str, float]:
    """Returns the metrics of probe name, run with its SETTINGS on (features, labels) pairs."""

    if name == "knn":
        return {"accuracy": probes.knn_accuracy(*train, *test, num_classes, **SETTINGS[name], device=device)}
    return probes.linear_probe(*train, *test, num_classes, **SETTINGS[name], device=device)


def main() -> None:
    """Probes the run's cached features and writes and prints one result per probe."""

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=pathlib.Path, help="a run directory, e.g. runs/ijepa_cifar10")
    parser.add_argument("probes", nargs="?", default="probe=knn,linear", help="the probes to run (default all)")
    parser.add_argument(
        "--device", choices=("auto", "cuda", "mps", "cpu"), default="auto", help="where the probes run (default auto)"
    )
    args = parser.parse_args()
    names = args.probes.removeprefix("probe=").split(",")
    if not args.probes.startswith("probe=") or any(name not in SETTINGS for name in names):
        parser.error(f"probes are {args.probes!r}; use probe= with one or more of: {', '.join(SETTINGS)}.")

    try:
        device = training_utils.pick_device(args.device)
    except RuntimeError as error:
        parser.error(str(error))

    try:
        # test first: a run that held no videos out refuses before the longer train extraction.
        test = features.run_features(args.run_dir, "test", device)
        train = features.run_features(args.run_dir, "train", device)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    config = load_config(str(args.run_dir / "config.yaml"))
    checkpoint = torch.load(args.run_dir / "ckpt.pt", map_location="cpu", mmap=True)
    num_classes = int(train[1].max()) + 1
    data = {
        "train_size": len(train[0]),
        "test_size": len(test[0]),
        "feature_dimension": train[0].shape[1],
        "num_classes": num_classes,
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_step": checkpoint["step"],
    }
    for name in names:
        metrics = probe(name, train, test, num_classes, device)
        result = {
            "schema": run.SCHEMA,
            "kind": name,
            "metrics": metrics,
            "config": config,
            "data": {**data, **SETTINGS[name]},
            "meta": run.run_metadata(device),
        }
        path = args.run_dir / f"result-{name}.json"
        run.write_result(result, path)
        print(f"{name}: {', '.join(f'{key} {value:.4g}' for key, value in metrics.items())}, wrote {path}")


if __name__ == "__main__":
    main()
