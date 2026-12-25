"""Latents of a world model's held-out frames beside the state, action and episode."""

import pathlib
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from jepa_playground import run, runtime, variants
from jepa_playground.data.episodes import EpisodeDataset, EpisodeSubset, split_episodes
from jepa_playground.eval import features
from jepa_playground.world_model import WorldModel

BATCH_SIZE = 64
CACHE = "latents.pt"
SETTINGS: dict[str, Any] = {"episodes": 200, "test_fraction": 0.2, "seed": 0}


def choose_episodes(dataset: EpisodeDataset, count: int, seed: int) -> EpisodeSubset:
    """Returns the frames of count episodes of dataset, drawn by seed; of every episode if it has no more."""

    episodes = dataset.episodes
    order = torch.randperm(len(episodes), generator=torch.Generator().manual_seed(seed))[:count]
    return EpisodeSubset(dataset, episodes[order.sort().values])


@torch.no_grad()
def extract_latents(model: WorldModel, dataset: EpisodeDataset, device: torch.device) -> dict[str, Tensor]:
    """Encodes every frame of dataset and keeps what the data says about it.

    Args:
        model: its `encode` gives a latent per frame, [B, T, D] or with tokens [B, T, N, D].
        dataset: windows of one step, so each is a frame, in episode order.

    Returns:
        Columns with a row per frame, on the CPU, in the dataset's order: "latents" ([F, D] float32, averaged over
        tokens), "episode" ([F], the episode of each frame), "step" ([F], its place in that episode from 0) and
        every column of the data but the pixels, such as "state" ([F, K]) and "action" ([F, A]).

    Raises:
        ValueError: if a window of dataset holds more than one step.
    """

    latents: list[Tensor] = []
    columns: dict[str, list[Tensor]] = {}
    for batch in DataLoader(dataset, batch_size=BATCH_SIZE):  # type: ignore[arg-type]
        pixels = batch.pop("pixels")  # [B, 1, H, W, C]
        if pixels.size(1) != 1:
            raise ValueError(f"the windows hold {pixels.size(1)} steps; latents are extracted from windows of one.")
        encoded = model.encode(pixels.movedim(-1, -3).to(device))[:, 0]  # [B, D] or [B, N, D]
        latents.append(encoded.reshape(len(encoded), -1, encoded.size(-1)).mean(dim=1).float().cpu())
        for key, values in batch.items():
            columns.setdefault(key, []).append(values[:, 0])

    episode = dataset.episode_ids.clone()
    # frames of an episode follow each other, so a frame's step is its distance from the episode's first frame.
    starts = torch.cat([torch.tensor([True]), episode[1:] != episode[:-1]]).nonzero().flatten()
    step = torch.arange(len(episode)) - starts[torch.searchsorted(starts, torch.arange(len(episode)), right=True) - 1]
    data = {key: torch.cat(values) for key, values in columns.items()}
    return {**data, "latents": torch.cat(latents), "episode": episode, "step": step}


def run_latents(
    run_dir: pathlib.Path,
    settings: dict[str, Any] | None = None,
    device: torch.device | None = None,
    trained: tuple[dict[str, Any], dict[str, Any]] | None = None,
    name: str = "ckpt.pt",
) -> dict[str, Tensor]:
    """Returns the latents of a run's world model on episodes it never trained on, cached in `run.evaluation_dir`.

    The cache is reused until the checkpoint is written again or the settings change.

    Args:
        settings: replaces entries of SETTINGS. episodes: how many held-out episodes to read, every frame of each.
            test_fraction: the share of those episodes marked for testing whatever is fitted on the rest.
            seed: fixes both choices, so every run of one dataset reads the same frames.
        device: where the encoder runs; None picks as runtime.device=auto does.
        trained: the run's config and checkpoint, if `run.load_trained` has already read them.
        name: the checkpoint in run_dir, as `run.load_trained` takes it.

    Returns:
        The columns of `extract_latents` and "test" ([F] bool, the frames of the episodes marked for testing).

    Raises:
        FileNotFoundError: if run_dir has no config.yaml or no such checkpoint.
        ValueError: if the run's variant is not a world model, or test_fraction leaves a side without an episode.
    """

    settings = {**SETTINGS, **(settings or {})}
    config, checkpoint = trained or run.load_trained(run_dir, name)
    method = variants.method(config)
    if method.load_world_model is None or method.held_out_episodes is None:
        raise ValueError(f"variant {config['variant']} is not a world model, so it has no latents of episodes.")

    stamp = features.checkpoint_stamp(run_dir / name, checkpoint)
    cache = run.evaluation_dir(run_dir, name) / CACHE
    if cache.is_file():
        cached = torch.load(cache)
        if cached["checkpoint"] == stamp and cached["settings"] == settings:
            columns: dict[str, Tensor] = cached["columns"]
            return columns

    device = device or runtime.pick_device("auto")
    model = method.load_world_model(config, checkpoint, device)
    dataset = choose_episodes(method.held_out_episodes(config, 1, 1), settings["episodes"], settings["seed"])
    test_episodes = split_episodes(dataset, settings["test_fraction"], settings["seed"])[1].episodes
    columns = extract_latents(model, dataset, device)
    columns["test"] = torch.isin(columns["episode"], test_episodes)
    cache.parent.mkdir(exist_ok=True)
    run.save(cache, {"columns": columns, "settings": settings, "checkpoint": stamp})
    return columns
