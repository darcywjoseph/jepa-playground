"""Mean-pooled features of a frozen encoder, and of a training run's target encoder cached in its run directory.

Usage: python -m jepa_playground.eval.features <run_dir> | --checkpoint <file> --config <yaml>
"""

import argparse
import pathlib
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from jepa_playground import configure_logging, variants
from jepa_playground.config import load_config
from jepa_playground.data import SPLITS
from jepa_playground.eval import diagnostics
from jepa_playground.utils import training_utils


@torch.no_grad()
def extract_features(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs a model in eval mode over a loader of (inputs, labels) batches and mean-pools its tokens.

    Args:
        model: its `encode` gives the tokens [B, N, D]; a module without one, a bare encoder, is called itself.

    Returns:
        (features [N, D] float32, labels [N]), both on the CPU, in the loader's order.
    """

    encode = getattr(model, "encode", model)
    features, labels = [], []
    with training_utils.eval_mode(model):
        for inputs, batch_labels in loader:
            features.append(encode(inputs.to(device)).mean(dim=1).float().cpu())  # [B, N, D] -> [B, D]
            labels.append(batch_labels)
    return torch.cat(features), torch.cat(labels)


def cache_path(run_dir: pathlib.Path, split: str) -> pathlib.Path:
    """Returns where `run_features` caches the features of split."""

    return run_dir / f"features-{split}.pt"


def checkpoint_stamp(checkpoint_file: pathlib.Path, checkpoint: dict[str, Any]) -> dict[str, int]:
    """Returns a fingerprint of a checkpoint file. A cache stores it and is rebuilt when the checkpoint changes."""

    written = checkpoint_file.stat()
    return {
        "epoch": checkpoint["epoch"],
        "step": checkpoint["step"],
        "written": written.st_mtime_ns,
        "bytes": written.st_size,
    }


def _check_source(config: dict[str, Any], split: str) -> None:
    """Raises ValueError unless split is known and the config's variant has feature extraction."""

    if split not in SPLITS:
        raise ValueError(f"split is {split!r}; use one of: {', '.join(SPLITS)}.")
    if variants.method(config).load_split is None:
        raise ValueError(f"variant {config['variant']!r} has no feature extraction: its data has no labelled splits.")


def checkpoint_features(
    config: dict[str, Any], checkpoint: dict[str, Any], split: str = "train", device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Returns (features [N, D], labels [N], class count of the data) of a loaded checkpoint's target encoder on split.

    Args:
        config: the config the checkpoint was trained with.
        checkpoint: holds the model's weights under "model".
        device: where the encoder runs; None picks as runtime.device=auto does.
    Raises:
        ValueError: if split is not train or test, the config's variant has no feature extraction or split is empty.
    """

    _check_source(config, split)
    method, phase = variants.method(config), variants.final_phase(config)
    assert method.load_split is not None
    device = device or training_utils.pick_device("auto")
    model, _, train_loader, *_ = method.build(config, device, phase)
    model.load_state_dict(checkpoint["model"])
    dataset, num_classes = method.load_split(config, split, phase)
    loader = DataLoader(dataset, batch_size=train_loader.batch_size, num_workers=config["data"]["num_workers"])
    return *extract_features(model, loader, device), num_classes


def run_features(
    run_dir: pathlib.Path, split: str = "train", device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (features [N, D], labels [N]) of a run's target encoder on split, cached in the run directory.

    The cache is reused until `ckpt.pt` is written again.

    Args:
        device: where the encoder runs; None picks as runtime.device=auto does.
    Raises:
        FileNotFoundError: if run_dir has no config.yaml or no ckpt.pt.
        ValueError: if split is not train or test, the run's variant has no feature extraction or split is empty.
    """

    if not (run_dir / "config.yaml").is_file():
        raise FileNotFoundError(f"{run_dir} is not a run directory: it has no config.yaml.")
    config = load_config(str(run_dir / "config.yaml"), check_shipped=False)
    _check_source(config, split)
    checkpoint_file = run_dir / "ckpt.pt"
    if not checkpoint_file.is_file():
        raise FileNotFoundError(f"{checkpoint_file} does not exist; train the run first.")

    checkpoint = torch.load(checkpoint_file, map_location="cpu", mmap=True)
    stamp = checkpoint_stamp(checkpoint_file, checkpoint)
    cache = cache_path(run_dir, split)
    if cache.is_file():
        cached = torch.load(cache)
        if cached["checkpoint"] == stamp and "num_classes" in cached:
            return cached["features"], cached["labels"]

    features, labels, num_classes = checkpoint_features(config, checkpoint, split, device)
    torch.save({"features": features, "labels": labels, "num_classes": num_classes, "checkpoint": stamp}, cache)
    return features, labels


def run_num_classes(run_dir: pathlib.Path) -> int:
    """Returns the class count of the data `run_features` last read the run's train features from."""

    return torch.load(cache_path(run_dir, "train"))["num_classes"]


def main() -> None:
    """Extracts or reads a run's cached features and prints their shape and diagnostics."""

    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=pathlib.Path, nargs="?", help="a run directory, e.g. runs/ijepa_cifar10")
    parser.add_argument("--checkpoint", type=pathlib.Path, help="a checkpoint outside a run directory; needs --config")
    parser.add_argument("--config", help="the YAML config --checkpoint was trained with")
    parser.add_argument("--split", choices=SPLITS, default="train", help="the dataset split (default train)")
    parser.add_argument(
        "--device", choices=("auto", "cuda", "mps", "cpu"), default="auto", help="where the encoder runs (default auto)"
    )
    args = parser.parse_args()
    if (args.run_dir is None) == (args.checkpoint is None) or (args.checkpoint is None) != (args.config is None):
        parser.error("give a run directory, or --checkpoint with --config.")

    try:
        device = training_utils.pick_device(args.device)
    except RuntimeError as error:
        parser.error(str(error))

    try:
        if args.checkpoint is not None:
            # nothing is cached: a file outside a run directory has no epoch and step to tell when it changed.
            checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True)
            features, *_ = checkpoint_features(
                load_config(args.config, check_shipped=False), checkpoint, args.split, device
            )
            source = str(args.checkpoint)
        else:
            cache = cache_path(args.run_dir, args.split)
            written_at = cache.stat().st_mtime_ns if cache.is_file() else None
            features, _ = run_features(args.run_dir, args.split, device)
            # run_features rewrites the cache only when it extracts anew.
            source = f"{'read cached' if cache.stat().st_mtime_ns == written_at else 'wrote'} {cache}"
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    std, std_min = diagnostics.feature_std(features)
    rank = diagnostics.effective_rank(features)
    print(f"{source}: features {list(features.shape)}, std {std:.4f} (min {std_min:.4f}), effective rank {rank:.1f}")


if __name__ == "__main__":
    main()
