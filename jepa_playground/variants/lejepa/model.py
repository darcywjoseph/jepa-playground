"""LeJEPA: an encoder and a projector, with no target encoder and no stop-gradient."""

from collections.abc import Callable

import torch
from torch import nn
from torchvision.ops import MLP

from jepa_playground import losses, regularizers
from jepa_playground.encoder import init_weights


class LeJEPA(nn.Module):
    """LeJEPA comprised of an encoder, the head that makes its embedding and the projector the loss is taken on.

    It follows the official minimal recipe (MINIMAL.md): every view is the same size and each is pulled toward the mean
    of all of them. The paper's full recipe draws two large global views and six small local ones instead.
    """

    comparison: losses.Comparison

    def __init__(
        self,
        encoder: nn.Module,
        embedding_dimension: int,
        num_views: int,
        head_dimension: int = 512,
        projector_hidden: int = 2048,
        projector_dimension: int = 16,
        regularizer: Callable[[torch.Tensor, int], torch.Tensor] | None = regularizers.sigreg,
        regularizer_weight: float = 0.0204,
    ) -> None:
        """
        Args:
            encoder: maps images [B, C, H, W] to tokens [B, N, D]. If it has a class token, that is pooled.
            embedding_dimension: D, the width of the encoder's tokens.
            num_views: V, how many augmented views of each image a batch holds.
            head_dimension: E, the width of the embedding, a linear map of the pooled tokens.
            projector_hidden: width of the projector's two hidden layers.
            projector_dimension: P, the width of the projections.
            regularizer: scalar penalty on one view's projections; see jepa_playground.regularizers.
            regularizer_weight: w. The loss is prediction loss + w * penalty, the paper's
                lambda * penalty + (1 - lambda) * prediction loss divided by 1 - lambda, with w = lambda / (1 - lambda).
        """

        super().__init__()

        self.num_views = num_views
        self.regularizer = regularizer
        self.regularizer_weight = regularizer_weight
        self.encoder = encoder
        self.head = nn.Linear(embedding_dimension, head_dimension)
        self.head.apply(init_weights)
        self.projector = MLP(
            head_dimension, [projector_hidden, projector_hidden, projector_dimension], norm_layer=nn.BatchNorm1d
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

        embeddings = self.encode(images).squeeze(1)  # [B * V, E]
        projections = self.projector(embeddings).unflatten(0, (-1, self.num_views))  # [B, V, P]

        # the mean over views keeps its gradient: it is the target and nothing is frozen.
        target = projections.mean(dim=1, keepdim=True)  # [B, 1, P]
        prediction_loss = (target - projections).square().mean()
        compared = target.detach().float()
        self.comparison = losses.Comparison(compared, None, lambda prediction: (compared - prediction).square().mean())
        if self.regularizer is None:
            return {"loss": prediction_loss}

        regularizer_loss = torch.stack([self.regularizer(view, step) for view in projections.unbind(dim=1)]).mean()
        return {
            "loss": prediction_loss + self.regularizer_weight * regularizer_loss,
            "prediction_loss": prediction_loss,
            "regularizer_loss": regularizer_loss,
        }

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Returns the embedding as one token [B, 1, E], the features evaluation uses; the projector is left out."""

        tokens = self.encoder(images)
        # the class token if the encoder has one, else the mean of its patch tokens.
        has_class_token = getattr(self.encoder, "class_token", None) is not None
        pooled = tokens[:, 0] if has_class_token else tokens.mean(dim=1)
        embedding: torch.Tensor = self.head(pooled).unsqueeze(1)
        return embedding

    def representations(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Returns the tokens `diagnostics.collapse_metrics` measures: only `encode`'s, as there is no predictor."""

        return {"": self.encode(images)}

    def trained_parts(self) -> dict[str, nn.Module]:
        """Returns the modules that gradients train, by the name their gradient norm is logged under."""

        return {"encoder": self.encoder, "linear_head": self.head, "projector": self.projector}
