"""The base of the masked-prediction JEPAs: a context encoder, a target encoder copied from it and a predictor."""

import copy
from collections.abc import Callable

import torch
from torch import nn

from jepa_playground import ema, targets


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
        target_normalization: Callable[[torch.Tensor], torch.Tensor] = targets.layer_norm,
        regularize_target: bool = False,
    ) -> None:
        """
        Args:
            encoder: the context encoder.
            predictor: predicts target tokens from context tokens.
            prediction_loss: scalar loss between predictions and targets; see jepa_playground.losses.
            target: how targets are made; see jepa_playground.targets. The default is the paper's EMA copy.
            regularizer: scalar penalty on the embeddings; see jepa_playground.regularizers.
            regularizer_weight: what the penalty is multiplied by before it is added to the loss.
            target_normalization: applied to the targets [B, N, D] before the loss. Only I-JEPA reads it.
            regularize_target: penalise the target embeddings [B, N, D] of the whole input too, before they are
                normalised, and average the two penalties. Only I-JEPA reads it.

        Raises:
            ValueError: if the encoder has a class token.
        """

        super().__init__()

        if getattr(encoder, "class_token", None) is not None:
            raise ValueError(
                f"{type(self).__name__} predicts patch tokens and has no place for a class token. "
                "Build the encoder with class_token=False."
            )

        self.prediction_loss = prediction_loss
        self.target = target
        self.regularizer = regularizer
        self.regularizer_weight = regularizer_weight
        self.target_normalization = target_normalization
        self.regularize_target = regularize_target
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
