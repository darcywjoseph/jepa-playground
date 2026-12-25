"""The base of the masked-prediction JEPAs: a context encoder, a target encoder copied from it and a predictor."""

import copy
from collections.abc import Callable, Sequence

import torch
from torch import nn

from jepa_playground import ema, losses, targets
from jepa_playground.encoder import gather_tokens
from jepa_playground.predictor import Positions


class JEPA(nn.Module):
    """A context encoder, an optional target encoder copied from it and a predictor; I-JEPA and V-JEPA add a forward."""

    comparison: losses.Comparison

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
        projector: nn.Module | None = None,
    ) -> None:
        """
        Args:
            encoder: the context encoder.
            predictor: predicts target tokens from context tokens and their `predictor.Positions`, both as wide as the
                projector gives them.
            prediction_loss: scalar loss between predictions and targets; see jepa_playground.losses.
            target: how targets are made; see jepa_playground.targets. The default is the paper's EMA copy.
            regularizer: scalar penalty on the embeddings; see jepa_playground.regularizers.
            regularizer_weight: what the penalty is multiplied by before it is added to the loss.
            target_normalization: applied to the targets [B, N, P] before the loss.
            regularize_target: penalise the target embeddings [B, N, P] of the whole input too, before they are
                normalised, with a penalty of its own in the average.
            projector: maps the encoder's tokens [..., D] to the [..., P] that the predictor, the loss and the
                regulariser see; None leaves them as they are.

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
        self.projector = nn.Identity() if projector is None else projector

        if target.copies:
            # target encoder and projector start as exact copies of the trained ones.
            self.target_encoder = copy.deepcopy(self.context_encoder).requires_grad_(False)
            self.target_projector = copy.deepcopy(self.projector).requires_grad_(False)

        self.predictor = predictor

    @property
    def evaluation_encoder(self) -> nn.Module:
        """The encoder that makes targets and evaluation features: the EMA copy if there is one, else the encoder."""

        return self.target_encoder if self.target.copies else self.context_encoder

    @property
    def evaluation_projector(self) -> nn.Module:
        """The projector the targets go through: the EMA copy if there is one, else the projector."""

        return self.target_projector if self.target.copies else self.projector

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        """Returns the evaluation encoder's tokens [B, N, D] of unmasked inputs, before the projector."""

        return self.evaluation_encoder(inputs)

    def representations(self, inputs: torch.Tensor, *masks: torch.Tensor) -> dict[str, torch.Tensor]:
        """Returns the tokens `diagnostics.collapse_metrics` measures.

        Args:
            inputs: unmasked inputs, as `encode` takes them.
            masks: for each mask type, the [B, K] tokens the predictor is given the embeddings of and then the [B, M]
                it predicts. Give every input the same ones, or their positions alone make the predictions differ.
        """

        made = {"": self.encode(inputs)}
        if self.target.copies:
            made["context_encoder_"] = self.context_encoder(inputs)
        predictions = []
        for mask_index, (context_idx, target_idx) in enumerate(zip(masks[::2], masks[1::2], strict=True)):
            context = self.projector(self.context_encoder(inputs, keep_idx=context_idx))
            predictions.append(self.predictor(context, Positions(context_idx, target_idx, mask_index)))
        return {**made, "prediction_": torch.cat(predictions, dim=1)}

    def trained_parts(self) -> dict[str, nn.Module]:
        """Returns the modules that gradients train, by the name their gradient norm is logged under."""

        return {"encoder": self.context_encoder, "projector": self.projector, "predictor": self.predictor}

    def keep_comparison(
        self, target_embeddings: torch.Tensor, normalized_target: torch.Tensor, target_idxs: Sequence[torch.Tensor]
    ) -> None:
        """Keeps a step's targets [B, N, P], of which the loss sees those at target_idxs, for the diagnostics."""

        compared = normalized_target.detach().float()

        def prediction_loss(prediction: torch.Tensor) -> torch.Tensor:
            errors = [
                self.prediction_loss(gather_tokens(prediction, idx), gather_tokens(compared, idx))
                for idx in target_idxs
            ]
            return torch.stack(errors).mean()

        normalizes = normalized_target is not target_embeddings
        self.comparison = losses.Comparison(
            target_embeddings.detach().float(), compared if normalizes else None, prediction_loss
        )

    def update_target_encoder(self, momentum: float) -> None:
        """Moves the target encoder and projector via EMA to the trained ones; does nothing without an EMA copy."""

        if self.target.copies:
            copies = nn.ModuleList([self.target_encoder, self.target_projector])
            ema.ema_update(copies, nn.ModuleList([self.context_encoder, self.projector]), momentum)
