"""Mean-pooled features of a frozen encoder, and of a training run's target encoder cached in its run directory.

Usage: python -m jepa_playground.eval.features <run_dir> | --checkpoint <file> --config <yaml>
"""

import argparse
import pathlib
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from jepa_playground.config import load_config
from jepa_playground.data import SPLITS, images, video
from jepa_playground.eval import diagnostics
from jepa_playground.utils import training_utils
from jepa_playground.variants.ijepa.model import IJEPA
from jepa_playground.variants.vjepa.model import VJEPA
from jepa_playground.variants.vjepa2.model import VJEPA2


@torch.no_grad()
def extract_features(encoder: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs encoder in eval mode over a loader of (inputs, labels) batches and mean-pools its tokens.

    Returns:
        (features [N, D] float32, labels [N]), both on the CPU, in the loader's order.
    """

    was_training = encoder.training
    encoder.eval()
    features, labels = [], []
    try:
        for inputs, batch_labels in loader:
            features.append(encoder(inputs.to(device)).mean(dim=1).float().cpu())  # [B, N, D] -> [B, D]
            labels.append(batch_labels)
    finally:
        encoder.train(was_training)
    return torch.cat(features), torch.cat(labels)


def ijepa_source(config: dict[str, Any], split: str) -> tuple[nn.Module, Dataset, int]:
    """I-JEPA: the untrained model, and its image dataset (or its fake data) without augmentation."""

    data_config = config["data"]
    labelled = images.load_images(data_config["dataset"], data_config["data_dir"], split, fake=data_config["fake_data"])
    return IJEPA(**config["model"]), labelled.dataset, data_config["batch_size"]


def vjepa_source(config: dict[str, Any], split: str) -> tuple[nn.Module, Dataset, int]:
    """V-JEPA: the untrained model, and the centre clip of each video of its dataset (or its fake data)."""

    data_config, model_config = config["data"], config["model"]
    labelled = video.load_videos(
        data_config["dataset"],
        data_config["data_dir"],
        split,
        model_config["num_frames"],
        data_config["frame_stride"],
        model_config["image_size"],
        data_config["test_fraction"],
        fake=data_config["fake_data"],
    )
    return VJEPA(**model_config), labelled.dataset, data_config["batch_size"]


def vjepa2_source(config: dict[str, Any], split: str) -> tuple[nn.Module, Dataset, int]:
    """V-JEPA 2: as V-JEPA, at the clip length and batch size of the cooldown, the phase that writes ckpt.pt."""

    data_config, cooldown = config["data"], config["phases"]["cooldown"]
    labelled = video.load_videos(
        data_config["dataset"],
        data_config["data_dir"],
        split,
        cooldown["num_frames"],
        data_config["frame_stride"],
        config["model"]["image_size"],
        data_config["test_fraction"],
        fake=data_config["fake_data"],
    )
    model = VJEPA2(**{**config["model"], "num_frames": cooldown["num_frames"]})
    return model, labelled.dataset, cooldown["batch_size"]


# variant -> (model to load the checkpoint into, dataset of split, batch size)
SOURCES: dict[str, Callable[[dict[str, Any], str], tuple[nn.Module, Dataset, int]]] = {
    "ijepa": ijepa_source,
    "vjepa": vjepa_source,
    "vjepa2": vjepa2_source,
}


def cache_path(run_dir: pathlib.Path, split: str) -> pathlib.Path:
    """Returns where `run_features` caches the features of split."""

    return run_dir / f"features-{split}.pt"


def _check_source(config: dict[str, Any], split: str) -> None:
    """Raises ValueError unless split and the config's variant have feature extraction."""

    if split not in SPLITS:
        raise ValueError(f"split is {split!r}; use one of: {', '.join(SPLITS)}.")
    if config.get("variant") not in SOURCES:
        raise ValueError(
            f"variant {config.get('variant')!r} has no feature extraction yet; supported: {', '.join(SOURCES)}."
        )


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
    model, dataset, batch_size = SOURCES[config["variant"]](config, split)
    model.load_state_dict(checkpoint["model"])
    device = device or training_utils.pick_device("auto")
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=config["data"]["num_workers"])
    return extract_features(model.get_submodule("target_encoder").to(device), loader, device)


def run_features(
    run_dir: pathlib.Path, split: str = "train", device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (features [N, D], labels [N]) of a run's target encoder on split, cached in the run directory.

    The cache is reused until `ckpt.pt` has another epoch or step.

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
    stamp = {"epoch": checkpoint["epoch"], "step": checkpoint["step"]}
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
