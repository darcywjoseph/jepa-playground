"""A linear probe trained beside a model and a kNN check of an encoder, neither drawing on the global RNG."""

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.hooks import RemovableHandle

from jepa_playground.eval import features, probes


def watch_target_tokens(encoder: nn.Module) -> tuple[dict[str, torch.Tensor], RemovableHandle]:
    """Returns a dict whose "tokens" entry is refreshed with the encoder's tokens [B, N, D] of each unmasked input.

    Args:
        encoder: the encoder that makes a model's targets in its training forward pass.

    Returns:
        (the dict, the handle whose `remove` stops the watching).
    """

    watched: dict[str, torch.Tensor] = {}

    def keep(module: Any, args: Any, kwargs: dict[str, Any], output: torch.Tensor) -> None:
        # without an EMA copy this encoder also encodes the masked context. Skip that call.
        if kwargs.get("keep_idx") is None:
            watched.update(tokens=output)

    return watched, encoder.register_forward_hook(keep, with_kwargs=True)


class OnlineProbe:
    """A LayerNorm and a zero-initialised linear classifier, trained on detached [B, D] features."""

    def __init__(self, dimension: int, num_classes: int, lr: float, device: torch.device) -> None:
        linear = nn.utils.skip_init(nn.Linear, dimension, num_classes, device=device)
        nn.init.zeros_(linear.weight)
        nn.init.zeros_(linear.bias)
        # the norm keeps the probe's learning rate right while the scale of the features drifts.
        self.head = nn.Sequential(nn.LayerNorm(dimension, device=device), linear)
        self.optimizer = torch.optim.Adam(self.head.parameters(), lr=lr)

    def step(self, features: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Takes one optimiser step and returns the batch's (loss, accuracy) before it, as 0-dim tensors."""

        logits = self.head(features.detach().float())
        loss = F.cross_entropy(logits, labels)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.detach(), (logits.argmax(dim=1) == labels).float().mean()

    def state_dict(self) -> dict[str, Any]:
        """Returns the head's and its optimiser's state, for a checkpoint."""

        return {"head": self.head.state_dict(), "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restores what `state_dict` returned."""

        self.head.load_state_dict(state["head"])
        self.optimizer.load_state_dict(state["optimizer"])


def knn_check(model: nn.Module, train: Dataset, test: Dataset, batch_size: int, device: torch.device) -> float:
    """Returns `probes.knn_accuracy` of the mean-pooled features of two datasets of (input, class index).

    Args:
        model: a model with `encode`, or a bare encoder; see `features.extract_features`.
    """

    found = []
    for dataset in (train, test):
        # no workers (start-up outweighs unaugmented reads) and its own generator, so the global RNG is untouched.
        loader = DataLoader(dataset, batch_size=batch_size, generator=torch.Generator())
        found.append(features.extract_features(model, loader, device))
    (train_features, train_labels), (test_features, test_labels) = found
    num_classes = int(train_labels.max()) + 1
    return probes.knn_accuracy(train_features, train_labels, test_features, test_labels, num_classes, device=device)
