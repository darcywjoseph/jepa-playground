"""The model of I-JEPA, V-JEPA and V-JEPA 2: a context encoder, a target encoder copied from it and a predictor."""

import copy
from collections.abc import Callable, Sequence

import torch
from torch import nn

from jepa_playground import ema, losses, targets
from jepa_playground.encoder import gather_tokens
from jepa_playground.predictor import Positions
from jepa_playground.views import Batch, Mask


class JEPA(nn.Module):
    """Predicts the tokens each mask hides from those it shows. The methods differ in their parts and their masks."""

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

    def forward(self, inputs: torch.Tensor, masks: Sequence[Mask], step: int = 0) -> dict[str, torch.Tensor]:
        """Computes the loss of a batch.

        Args:
            inputs: images [B, C, H, W] or videos [B, C, T, H, W].
            masks: the masks of every input. Each gets a pass of the context encoder and one of the predictor.
            step: the optimiser step, passed to the regulariser.

        Returns:
            {"loss": scalar to backpropagate}: the prediction loss between predictions and normalised targets,
            averaged over every element of a mask's targets, then over masks. With a regulariser, "loss" also holds
            its weighted penalty, and "prediction_loss" and "regularizer_loss" (unweighted, averaged over what is
            penalised: each mask's context and, if asked, the whole input) hold the two parts.
        """

        with torch.set_grad_enabled(self.target.gradient and torch.is_grad_enabled()):
            target_embeddings = self.evaluation_projector(self.evaluation_encoder(inputs))  # [B, N, P]
            normalized_target = self.target_normalization(target_embeddings)
        self.keep_comparison(target_embeddings, normalized_target, masks)

        prediction_losses, penalized = [], []
        for mask_index, (context_idx, target_idxs) in enumerate(masks):
            context_embeddings = self.projector(self.context_encoder(inputs, keep_idx=context_idx))  # [B, K, P]

            # one predictor call for all of the mask's targets, stacked along the batch.
            num_targets = len(target_idxs)
            positions = Positions(context_idx.repeat(num_targets, 1), torch.cat(target_idxs), mask_index)
            prediction = self.predict(context_embeddings.repeat(num_targets, 1, 1), positions)
            target = torch.cat([gather_tokens(normalized_target, idx) for idx in target_idxs])

            prediction_losses.append(self.compare(prediction, target))
            penalized.append(context_embeddings)

        penalties = []
        if self.regularizer is not None:
            if self.regularize_target:
                penalized.append(target_embeddings)
            # one mean-pooled embedding per input, so the penalty is about spread across the batch.
            penalties = [self.regularizer(embeddings.mean(dim=1), step) for embeddings in penalized]
        return losses.combine(prediction_losses, penalties, self.regularizer_weight)

    def predict(self, context: torch.Tensor, positions: Positions) -> torch.Tensor:
        """Returns the predictions [B, M, P], of a training step and of the diagnostics alike."""

        return self.predictor(context, positions)

    def compare(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Returns the scalar loss of predictions, of a training step and of the diagnostics alike."""

        return self.prediction_loss(prediction, target)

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
            masks: for each mask, the [B, K] tokens the predictor is given the embeddings of and then the [B, M]
                it predicts. Give every input the same ones, or their positions alone make the predictions differ.
        """

        made = {"": self.encode(inputs)}
        if self.target.copies:
            made["context_encoder_"] = self.context_encoder(inputs)
        predictions = []
        for mask_index, (context_idx, target_idx) in enumerate(zip(masks[::2], masks[1::2], strict=True)):
            context = self.projector(self.context_encoder(inputs, keep_idx=context_idx))
            predictions.append(self.predict(context, Positions(context_idx, target_idx, mask_index)))
        return {**made, "prediction_": torch.cat(predictions, dim=1)}

    def trained_parts(self) -> dict[str, nn.Module]:
        """Returns the modules that gradients train, by the name their gradient norm is logged under."""

        return {"encoder": self.context_encoder, "projector": self.projector, "predictor": self.predictor}

    def keep_comparison(
        self, target_embeddings: torch.Tensor, normalized_target: torch.Tensor, masks: Sequence[Mask]
    ) -> None:
        """Keeps a step's targets [B, N, P], of which the loss sees those the masks ask for, for the diagnostics."""

        compared = normalized_target.detach().float()

        def prediction_loss(prediction: torch.Tensor) -> torch.Tensor:
            errors = [
                torch.stack(
                    [
                        self.compare(gather_tokens(prediction, idx), gather_tokens(compared, idx))
                        for idx in mask.target_idxs
                    ]
                ).mean()
                for mask in masks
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


def training_step(model: JEPA, batch: Batch, step: int) -> dict[str, torch.Tensor]:
    """Returns {"loss": the loss to backpropagate, and its parts if regularised} for a batch on the model's device.

    Args:
        step: the optimiser step, which seeds the regulariser.
    """

    terms: dict[str, torch.Tensor] = model(batch.inputs, batch.masks, step)
    return terms
