"""LeJEPA: an encoder, a linear head and a projector, with no target encoder."""

from collections.abc import Callable

import torch
from torch import nn

from jepa_playground import losses, regularizers, targets
from jepa_playground.encoder import CLASS_TOKEN
from jepa_playground.predictor import NoPredictor


class LeJEPA(nn.Module):
    """LeJEPA comprised of an encoder, the head that makes its embedding and the projector the loss is taken on.

    It follows the official minimal recipe (MINIMAL.md): every view is the same size and each is pulled toward the mean
    of all of them. The paper's full recipe draws two large global views and six small local ones instead.
    """

    comparison: losses.Comparison

    def __init__(
        self,
        encoder: nn.Module,
        head: nn.Module,
        projector: nn.Module,
        num_views: int,
        pool: Callable[[torch.Tensor], torch.Tensor] = CLASS_TOKEN,
        predictor: nn.Module | None = None,
        prediction_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = losses.mse,
        target: targets.Target = targets.BACKPROP,
        regularizer: Callable[[torch.Tensor, int], torch.Tensor] | None = regularizers.sigreg,
        regularizer_weight: float = 0.0204,
        target_normalization: Callable[[torch.Tensor], torch.Tensor] = targets.unchanged,
    ) -> None:
        """
        Args:
            encoder: maps images [B, C, H, W] to tokens [B, N, D].
            head: maps the pooled token [B, D] to the embedding [B, E].
            projector: maps the embedding to the [B, P] that the loss and the regulariser see.
            num_views: V, how many augmented views of each image a batch holds.
            pool: makes the encoder's tokens one, [B, 1, D].
            predictor: predicts an image's target from each view's projection [B, V, P]; None compares them as they are.
            prediction_loss: scalar loss between predictions and targets; see jepa_playground.losses.
            target: whether the loss reaches the encoder through the target too; see jepa_playground.targets.
            regularizer: scalar penalty on one view's projections; see jepa_playground.regularizers.
            regularizer_weight: w. The loss is prediction loss + w * penalty, the paper's
                lambda * penalty + (1 - lambda) * prediction loss divided by 1 - lambda, with w = lambda / (1 - lambda).
            target_normalization: applied to the targets [B, 1, P] before the loss.

        Raises:
            ValueError: if target asks for an EMA copy.
        """

        super().__init__()

        if target.copies:
            raise ValueError("LeJEPA keeps no EMA copy of its encoder to make targets with.")

        self.num_views = num_views
        self.pool = pool
        self.prediction_loss = prediction_loss
        self.target = target
        self.regularizer = regularizer
        self.regularizer_weight = regularizer_weight
        self.target_normalization = target_normalization
        self.encoder = encoder
        self.head = head
        self.projector = projector
        self.predictor = NoPredictor() if predictor is None else predictor

    def forward(self, images: torch.Tensor, step: int = 0) -> dict[str, torch.Tensor]:
        """Compute loss for a batch.

        Args:
            images: views of shape [B * V, C, H, W], the V views of an image next to each other.
            step: the optimiser step, passed to the regulariser.

        Returns:
            {"loss": scalar to backpropagate, "prediction_loss": the loss between each view's prediction and the mean
            projection of its image, "regularizer_loss": the penalty, averaged over views}. Without a regulariser there
            is only "loss", the prediction loss.
        """

        embeddings = self.encode(images).squeeze(1)  # [B * V, E]
        projections = self.projector(embeddings).unflatten(0, (-1, self.num_views))  # [B, V, P]

        with torch.set_grad_enabled(self.target.gradient and torch.is_grad_enabled()):
            target = projections.mean(dim=1, keepdim=True)  # [B, 1, P]
            normalized_target = self.target_normalization(target)
        self.keep_comparison(target, normalized_target)

        predictions = self.predictor(projections)
        prediction_loss = self.prediction_loss(predictions, normalized_target.expand_as(predictions))
        penalties = []
        if self.regularizer is not None:
            penalties = [self.regularizer(view, step) for view in projections.unbind(dim=1)]
        return losses.combine([prediction_loss], penalties, self.regularizer_weight)

    def keep_comparison(self, target: torch.Tensor, normalized_target: torch.Tensor) -> None:
        """Keeps a step's targets [B, 1, P] and what the loss compares with them, for the diagnostics."""

        compared = normalized_target.detach().float()
        self.comparison = losses.Comparison(
            target.detach().float(),
            None if normalized_target is target else compared,
            lambda prediction: self.prediction_loss(prediction, compared),
        )

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Returns the embedding as one token [B, 1, E], the features evaluation uses; the projector is left out."""

        embedding: torch.Tensor = self.head(self.pool(self.encoder(images)).squeeze(1)).unsqueeze(1)
        return embedding

    def representations(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Returns the tokens `diagnostics.collapse_metrics` measures, here only `encode`'s."""

        return {"": self.encode(images)}

    def trained_parts(self) -> dict[str, nn.Module]:
        """Returns the modules that gradients train, by the name their gradient norm is logged under."""

        return {
            "encoder": self.encoder,
            "linear_head": self.head,
            "projector": self.projector,
            "predictor": self.predictor,
        }
