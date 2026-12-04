"""I-JEPA (Image-JEPA): context encoder, EMA target encoder + predictor."""

import copy
from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F

from jepa_playground import ema, losses
from jepa_playground.encoder import gather_tokens


class IJEPA(nn.Module):
    """I-JEPA comprised of cotext encoder, target encoder and predictor."""

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        prediction_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = losses.smooth_l1,
    ) -> None:
        """
        Args:
            encoder: the context encoder; the target encoder starts as a copy of it.
            predictor: predicts target tokens from context tokens.
            prediction_loss: scalar loss between predictions and targets; see jepa_playground.losses.
        """

        super().__init__()

        self.prediction_loss = prediction_loss
        self.context_encoder = encoder

        # target encoder starts as an exact copy of the context encoder.
        self.target_encoder = copy.deepcopy(self.context_encoder)
        self.target_encoder.requires_grad_(False)

        self.predictor = predictor

    def forward(
        self,
        images: torch.Tensor,
        context_idx: torch.Tensor,
        target_idxs: list[torch.Tensor],
    ) -> torch.Tensor:
        """Compute loss for a batch.

        Args:
            images: images of shape [B, C, H, W].
            context_idx: visible patch indices, shape [B, K].
            target_idxs: one [B, M] tensor of patch indices to predict per target block.

        Returns:
            Scalar loss: the prediction loss between predictions and layer-normed targets. The default, smooth L1,
            follows the official code. The paper (equation 1) states a squared L2 distance, which is mse.
        """

        with torch.no_grad():
            # target embeddings – target encoder is given the whole image
            target_embeddings = self.target_encoder(images)  # [B, N, D]
            # each patch's embeddings is rescaled to mean 0, spread 1 (no learned scale nor shift)
            target_embeddings = F.layer_norm(target_embeddings, (target_embeddings.size(-1),))

        # context encoder sees only the visible patches
        context_embeddings = self.context_encoder(images, keep_idx=context_idx)  # [B, no.patches, D]

        # predictor predicts every target block in a single predictor call. (stacked them along B dim)
        # parallelised version of applying predictor every time
        num_blocks = len(target_idxs)
        all_target_idx = torch.cat(target_idxs, dim=0)
        prediction = self.predictor(
            context_embeddings.repeat(num_blocks, 1, 1), context_idx.repeat(num_blocks, 1), all_target_idx
        )
        target = torch.cat([gather_tokens(target_embeddings, idx) for idx in target_idxs], dim=0)

        return self.prediction_loss(prediction, target)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Returns the target encoder's tokens [B, N, D] of unmasked images, the features evaluation uses."""

        return self.target_encoder(images)

    def update_target_encoder(self, momentum: float) -> None:
        """Moves the target encoder via EMA to the context encoder."""

        ema.ema_update(self.target_encoder, self.context_encoder, momentum)
