"""V-JEPA (Video-JEPA): context encoder, target encoder + predictor."""

import copy
from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F

from jepa_playground import ema, losses, targets
from jepa_playground.encoder import gather_tokens


class VJEPA(nn.Module):
    """V-JEPA. Context encoder, target encoder + predictor. V-JEPA 2 is this model built from 3D-RoPE parts."""

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        prediction_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = losses.l1,
        target: targets.Target = targets.EMA,
        regularizer: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
        regularizer_weight: float = 0.0,
    ) -> None:
        """
        Args:
            encoder: the context encoder.
            predictor: predicts target tokens from context tokens, given the index of the mask type as well.
            prediction_loss: scalar loss between predictions and targets; see jepa_playground.losses.
            target: how targets are made; see jepa_playground.targets. The default is the paper's EMA copy.
            regularizer: scalar penalty on the context embeddings; see jepa_playground.regularizers.
            regularizer_weight: what the penalty is multiplied by before it is added to the loss.

        Raises:
            ValueError: if the encoder has a class token.
        """

        super().__init__()

        # targets are gathered by patch index and the sin-cos predictor adds one position per context token.
        if getattr(encoder, "class_token", None) is not None:
            raise ValueError(
                "V-JEPA predicts patch tokens and has no place for a class token. "
                "Build the encoder with class_token=False."
            )

        self.prediction_loss = prediction_loss
        self.target = target
        self.regularizer = regularizer
        self.regularizer_weight = regularizer_weight
        self.context_encoder = encoder

        if target.copies:
            self.target_encoder = copy.deepcopy(self.context_encoder)
            self.target_encoder.requires_grad_(False)

        self.predictor = predictor

    def forward(
        self,
        videos: torch.Tensor,
        context_idxs: list[torch.Tensor],
        target_idxs: list[torch.Tensor],
        step: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Compute loss on a batch.

        Args:
            videos: video of shape [B, C, T, H, W].
            context_idxs: one [B, K] tensor of visible token indices per mask type.
            target_idxs: one [B, M] tensor of token indices to predict per mask type.
            step: the optimiser step, passed to the regulariser.

        Returns:
            {"loss": scalar to backpropagate}: the prediction loss between predictions and layer-normed targets,
            averaged over every element of a mask type, then over mask types. The default is L1. With a regulariser,
            "loss" also holds its weighted penalty, and "prediction_loss" and "regularizer_loss" (unweighted, averaged
            over mask types) hold the two parts.
        """

        with torch.set_grad_enabled(self.target.gradient and torch.is_grad_enabled()):
            target_embeddings = self.evaluation_encoder(videos)  # [B, N, D]
            target_embeddings = F.layer_norm(target_embeddings, (target_embeddings.size(-1),))

        prediction_losses, penalties = [], []
        # masks may be different sizes so each gets its own context + predictor pass.
        for mask_index, (context_idx, target_idx) in enumerate(zip(context_idxs, target_idxs, strict=True)):
            context_embeddings = self.context_encoder(videos, keep_idx=context_idx)  # [B, K, D]
            prediction = self.predictor(context_embeddings, context_idx, target_idx, mask_index)  # [B, M, D]
            target = gather_tokens(target_embeddings, target_idx)  # [B, M, D]

            prediction_losses.append(self.prediction_loss(prediction, target))
            if self.regularizer is not None:
                # one mean-pooled embedding per video, so the penalty is about spread across the batch.
                penalties.append(self.regularizer(context_embeddings.mean(dim=1), step))

        prediction_loss = torch.stack(prediction_losses).mean()
        if not penalties:
            return {"loss": prediction_loss}

        regularizer_loss = torch.stack(penalties).mean()
        return {
            "loss": prediction_loss + self.regularizer_weight * regularizer_loss,
            "prediction_loss": prediction_loss,
            "regularizer_loss": regularizer_loss,
        }

    @property
    def evaluation_encoder(self) -> nn.Module:
        """The encoder that makes targets and evaluation features: the EMA copy if there is one, else the encoder."""

        return self.target_encoder if self.target.copies else self.context_encoder

    def encode(self, videos: torch.Tensor) -> torch.Tensor:
        """Returns the evaluation encoder's tokens [B, N, D] of unmasked videos, the features evaluation uses."""

        return self.evaluation_encoder(videos)

    def update_target_encoder(self, momentum: float) -> None:
        """Moves the target encoder via EMA to the context encoder; does nothing without an EMA copy."""

        if self.target.copies:
            ema.ema_update(self.target_encoder, self.context_encoder, momentum)
