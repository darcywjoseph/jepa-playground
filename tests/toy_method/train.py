"""A whole method in one file: a linear autoencoder on random vectors, trained with the shared run tools.

Usage: python -m tests.toy_method.train tests/toy_method/config.yaml run.dir=/tmp/runs
"""

import argparse
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from jepa_playground import configure_logging, run
from jepa_playground.config import load_config
from jepa_playground.data import Labelled
from jepa_playground.utils import training_utils


class Toy(nn.Module):
    """Encodes a vector to one token and decodes it back."""

    def __init__(self, input_dimension: int, embedding_dimension: int) -> None:
        super().__init__()
        self.encoder = nn.Linear(input_dimension, embedding_dimension)
        self.decoder = nn.Linear(embedding_dimension, input_dimension)

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        """Returns tokens [B, 1, D], the features evaluation uses."""

        return self.encoder(inputs).unsqueeze(1)


def load_split(config: dict[str, Any], split: str, phase: str | None = None) -> Labelled:
    """Returns random vectors labelled by the sign of their first number; each split has its own seed."""

    generator = torch.Generator().manual_seed(int(split == "test"))
    inputs = torch.randn(config["data"]["num_samples"], config["model"]["input_dimension"], generator=generator)
    return Labelled(TensorDataset(inputs, (inputs[:, 0] > 0).long()), num_classes=2)


def build(
    config: dict[str, Any], device: torch.device, phase: str | None = None
) -> tuple[Toy, torch.optim.Optimizer, DataLoader]:
    """Builds the model, its optimiser and the training loader of (inputs [B, D_in], labels [B])."""

    model = Toy(config["model"]["input_dimension"], config["model"]["embedding_dimension"]).to(device)
    optimization = config["optimization"]
    optimizer = torch.optim.AdamW(
        training_utils.sort_parameter_groups(model), lr=optimization["lr"], weight_decay=optimization["weight_decay"]
    )
    loader = DataLoader(load_split(config, "train").dataset, batch_size=config["data"]["batch_size"], shuffle=True)
    return model, optimizer, loader


def training_step(model: Toy, batch: Sequence[Any], step: int) -> dict[str, torch.Tensor]:
    """Returns {"loss": the squared error of the reconstruction} for one batch on the model's device."""

    inputs, _ = batch
    return {"loss": (model.decoder(model.encoder(inputs)) - inputs).square().mean()}


def train(config: dict[str, Any]) -> Toy:
    """Trains in the config's run directory, resuming from its checkpoint if run.resume is set."""

    device = training_utils.pick_device(config["runtime"]["device"])
    path = run.start_run(config, device)
    model, optimizer, loader = build(config, device)
    state = run.load_checkpoint(path)
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    first_epoch, step = (0, 0) if state is None else (state["epoch"] + 1, state["step"])

    for epoch in range(first_epoch, config["optimization"]["epochs"]):
        run.seed_epoch(config["run"]["seed"], epoch)
        for inputs, labels in loader:
            loss = training_step(model, (inputs.to(device), labels), step)["loss"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            run.log(path, {"step": step, "epoch": epoch, "loss": loss.item()})
            step += 1
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "step": step}
        run.save_checkpoint(path, {**state, "config": config})
    return model


def main() -> None:
    """Reads the config and overrides, then trains."""

    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="Path to a YAML config, e.g. tests/toy_method/config.yaml")
    parser.add_argument("overrides", nargs="*", help="config values to replace, as section.key=value")
    args = parser.parse_args()
    train(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
