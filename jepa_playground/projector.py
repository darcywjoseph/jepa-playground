"""JEPA projector. Maps the encoder's embeddings to the space a method predicts and regularises in."""

from collections.abc import Sequence

import torch
from torch import nn
from torchvision.ops import MLP


class NoProjector(nn.Identity):
    """Gives the embeddings back as they are."""


class MLPProjector(nn.Module):
    """Linear layers with batch norm and an activation between them, applied to each token on its own."""

    def __init__(
        self, embedding_dimension: int, hidden: Sequence[int], activation: type[nn.Module], dimension: int
    ) -> None:
        """
        Args:
            embedding_dimension: width of the encoder's embeddings, D.
            hidden: width of each hidden layer.
            dimension: width of what comes out, P.
        """

        super().__init__()

        self.mlp = MLP(embedding_dimension, [*hidden, dimension], nn.BatchNorm1d, activation)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Returns embeddings [..., D] as [..., P]. Batch norm takes its statistics over every token."""

        projected: torch.Tensor = self.mlp(embeddings.flatten(0, -2))
        return projected.unflatten(0, embeddings.shape[:-1])
