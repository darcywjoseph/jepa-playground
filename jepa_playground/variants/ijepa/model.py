"""I-JEPA (Image-JEPA), and the encoders and predictor it shares with V-JEPA."""

import copy
from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F

from jepa_playground import ema, targets
from jepa_playground.encoder import gather_tokens


class JEPA(nn.Module):
    """A context encoder, an optional target encoder copied from it and a predictor; I-JEPA and V-JEPA add a forward."""

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        prediction_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        target: targets.Target = targets.EMA,
        regularizer: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
        regularizer_weight: float = 0.0,
    ) -> None:
        """
        Args:
            encoder: the context encoder.
            predictor: predicts target tokens from context tokens.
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
                f"{type(self).__name__} predicts patch tokens and has no place for a class token. "
                "Build the encoder with class_token=False."
            )

        self.prediction_loss = prediction_loss
        self.target = target
        self.regularizer = regularizer
        self.regularizer_weight = regularizer_weight
        self.context_encoder = encoder

        if target.copies:
            # target encoder starts as an exact copy of the context encoder.
            self.target_encoder = copy.deepcopy(self.context_encoder)
            self.target_encoder.requires_grad_(False)

        self.predictor = predictor

    @property
    def evaluation_encoder(self) -> nn.Module:
        """The encoder that makes targets and evaluation features: the EMA copy if there is one, else the encoder."""

        return self.target_encoder if self.target.copies else self.context_encoder

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        """Returns the evaluation encoder's tokens [B, N, D] of unmasked inputs, the features evaluation uses."""

        return self.evaluation_encoder(inputs)

    def update_target_encoder(self, momentum: float) -> None:
        """Moves the target encoder via EMA to the context encoder; does nothing without an EMA copy."""

        if self.target.copies:
            ema.ema_update(self.target_encoder, self.context_encoder, momentum)


class IJEPA(JEPA):
    """I-JEPA: one context block per image, from which the predictor predicts every target block."""

    def forward(
        self,
        images: torch.Tensor,
        context_idx: torch.Tensor,
        target_idxs: list[torch.Tensor],
        step: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Compute loss for a batch.

        Args:
            images: images of shape [B, C, H, W].
            context_idx: visible patch indices, shape [B, K].
            target_idxs: one [B, M] tensor of patch indices to predict per target block.
            step: the optimiser step, passed to the regulariser.

        Returns:
            {"loss": scalar to backpropagate}: the prediction loss between predictions and layer-normed targets. The
            shipped config's smooth L1 follows the official code. The paper (equation 1) states a squared L2 distance,
            which is mse. With a regulariser, "loss" also holds its weighted penalty, and "prediction_loss" and
            "regularizer_loss" (unweighted) hold the two parts.
        """

        with torch.set_grad_enabled(self.target.gradient and torch.is_grad_enabled()):
            # target embeddings – target encoder is given the whole image
            target_embeddings = self.evaluation_encoder(images)  # [B, N, D]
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

        prediction_loss = self.prediction_loss(prediction, target)
        if self.regularizer is None:
            return {"loss": prediction_loss}

        # one mean-pooled embedding per image, so the penalty is about spread across the batch.
        regularizer_loss = self.regularizer(context_embeddings.mean(dim=1), step)
        return {
            "loss": prediction_loss + self.regularizer_weight * regularizer_loss,
            "prediction_loss": prediction_loss,
            "regularizer_loss": regularizer_loss,
        }
