"""LeJEPA: an encoder and a projector, with no target encoder and no stop-gradient."""

from collections.abc import Callable

import torch
from torch import nn
from torchvision.ops import MLP

from jepa_playground import regularizers


class LeJEPA(nn.Module):
    """LeJEPA comprised of an encoder and the projector whose outputs the loss is taken on."""

    def __init__(
        self,
        encoder: nn.Module,
        embedding_dimension: int,
        num_views: int,
        projector_hidden: int = 2048,
        projector_dimension: int = 16,
        regularizer: Callable[[torch.Tensor, int], torch.Tensor] | None = regularizers.sigreg,
        regularizer_weight: float = 0.02,
    ) -> None:
        """
        Args:
            encoder: maps images [B, C, H, W] to tokens [B, N, D].
            embedding_dimension: D, the width of the encoder's tokens.
            num_views: V, how many augmented views of each image a batch holds.
            projector_hidden: width of the projector's two hidden layers.
            projector_dimension: P, the width of the projections.
            regularizer: scalar penalty on one view's projections; see jepa_playground.regularizers.
            regularizer_weight: lambda. The loss is lambda * penalty + (1 - lambda) * prediction loss.
        """

        super().__init__()

        self.num_views = num_views
        self.regularizer = regularizer
        self.regularizer_weight = regularizer_weight
        self.encoder = encoder
        self.projector = MLP(
            embedding_dimension, [projector_hidden, projector_hidden, projector_dimension], norm_layer=nn.BatchNorm1d
        )

    def forward(self, images: torch.Tensor, step: int = 0) -> dict[str, torch.Tensor]:
        """Compute loss for a batch.

        Args:
            images: views of shape [B * V, C, H, W], the V views of an image next to each other.
            step: the optimiser step, passed to the regulariser.

        Returns:
            {"loss": scalar to backpropagate, "prediction_loss": the squared distance of each view's projection to
            the mean projection of its image, "regularizer_loss": the penalty, averaged over views}. Without a
            regulariser there is only "loss", the prediction loss.
        """

        embeddings = self.encoder(images).mean(dim=1)  # [B * V, D]
        projections = self.projector(embeddings).unflatten(0, (-1, self.num_views))  # [B, V, P]

        # the mean over views keeps its gradient: it is the target and nothing is frozen.
        prediction_loss = (projections.mean(dim=1, keepdim=True) - projections).square().mean()
        if self.regularizer is None:
            return {"loss": prediction_loss}

        regularizer_loss = torch.stack([self.regularizer(view, step) for view in projections.unbind(dim=1)]).mean()
        weight = self.regularizer_weight
        return {
            "loss": weight * regularizer_loss + (1 - weight) * prediction_loss,
            "prediction_loss": prediction_loss,
            "regularizer_loss": regularizer_loss,
        }

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Returns the encoder's tokens [B, N, D], the features evaluation uses; the projector is left out."""

        tokens: torch.Tensor = self.encoder(images)
        return tokens
