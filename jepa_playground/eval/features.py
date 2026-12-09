"""Mean-pooled features of a frozen encoder, and of a training run's target encoder cached in its run directory.

Usage: python -m jepa_playground.eval.features <run_dir> | --checkpoint <file> --config <yaml>
"""

import argparse
import contextlib
import pathlib
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from jepa_playground import variants
from jepa_playground.config import load_config
from jepa_playground.data import SPLITS
from jepa_playground.eval import diagnostics
from jepa_playground.utils import training_utils


@contextlib.contextmanager
def eval_mode(model: nn.Module) -> Iterator[None]:
    """Puts a model in eval mode and, at the end, gives each of its modules the mode it had."""

    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, mode in modes:
            module.training = mode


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
    with eval_mode(model):
        for inputs, batch_labels in loader:
            features.append(encode(inputs.to(device)).mean(dim=1).float().cpu())  # [B, N, D] -> [B, D]
            labels.append(batch_labels)
    return torch.cat(features), torch.cat(labels)


def cache_path(run_dir: pathlib.Path, split: str) -> pathlib.Path:
    """Returns where `run_features` caches the features of split."""

    return run_dir / f"features-{split}.pt"


def _check_source(config: dict[str, Any], split: str) -> None:
    """Raises ValueError unless split is known and the config's variant has feature extraction."""

    if split not in SPLITS:
        raise ValueError(f"split is {split!r}; use one of: {', '.join(SPLITS)}.")
    if not hasattr(variants.train_module(config), "load_split"):
        raise ValueError(f"variant {config['variant']!r} has no feature extraction: its data has no labelled splits.")


def checkpoint_features(
    config: dict[str, Any], checkpoint: dict[str, Any], split: str = "train", device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (features [N, D], labels [N]) of the target encoder in a loaded checkpoint, on split.

    Args:
        config: the config the checkpoint was trained with.
        checkpoint: holds the model's weights under "model".
        device: where the encoder runs; None picks as runtime.device=auto does.
    Raises:
        ValueError: if split is not train or test, the config's variant has no feature extraction or split is empty.
    """

    _check_source(config, split)
    module, phase = variants.train_module(config), variants.final_phase(config)
    device = device or training_utils.pick_device("auto")
    model, _, train_loader, *_ = module.build(config, device, phase)
    model.load_state_dict(checkpoint["model"])
    dataset = module.load_split(config, split, phase).dataset
    loader = DataLoader(dataset, batch_size=train_loader.batch_size, num_workers=config["data"]["num_workers"])
    return extract_features(model, loader, device)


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
    config = load_config(str(run_dir / "config.yaml"))
    _check_source(config, split)
    checkpoint_file = run_dir / "ckpt.pt"
    if not checkpoint_file.is_file():
        raise FileNotFoundError(f"{checkpoint_file} does not exist; train the run first.")

    checkpoint = torch.load(checkpoint_file, map_location="cpu", mmap=True)
    # epoch and step alone would take another run's checkpoint, saved into this directory, for the cached one.
    written = checkpoint_file.stat()
    stamp = {
        "epoch": checkpoint["epoch"],
        "step": checkpoint["step"],
        "written": written.st_mtime_ns,
        "bytes": written.st_size,
    }
    cache = cache_path(run_dir, split)
    if cache.is_file():
        cached = torch.load(cache)
        if cached["checkpoint"] == stamp:
            return cached["features"], cached["labels"]

    features, labels = checkpoint_features(config, checkpoint, split, device)
    torch.save({"features": features, "labels": labels, "checkpoint": stamp}, cache)
    return features, labels


def main() -> None:
    """Extracts or reads a run's cached features and prints their shape and diagnostics."""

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
            features, _ = checkpoint_features(load_config(args.config), checkpoint, args.split, device)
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
