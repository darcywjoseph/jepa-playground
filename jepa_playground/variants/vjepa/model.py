"""V-JEPA (Video-JEPA): context encoder, target encoder + predictor."""

import torch

from jepa_playground import losses
from jepa_playground.encoder import gather_tokens
from jepa_playground.jepa import JEPA
from jepa_playground.predictor import Positions


class VJEPA(JEPA):
    """V-JEPA: a context and a predictor pass per mask type. V-JEPA 2 is this model built from 3D-RoPE parts."""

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
            {"loss": scalar to backpropagate}: the prediction loss between predictions and normalised targets,
            averaged over every element of a mask type, then over mask types. The shipped configs use L1. With a
            regulariser, "loss" also holds its weighted penalty, and "prediction_loss" and "regularizer_loss"
            (unweighted, averaged over what is penalised: each mask type's context and, if asked, the whole video)
            hold the two parts.
        """

        with torch.set_grad_enabled(self.target.gradient and torch.is_grad_enabled()):
            target_embeddings = self.evaluation_projector(self.evaluation_encoder(videos))  # [B, N, P]
            normalized_target = self.target_normalization(target_embeddings)
        self.keep_comparison(target_embeddings, normalized_target, target_idxs)

        prediction_losses, penalized = [], []
        # masks may be different sizes so each gets its own context + predictor pass.
        for mask_index, (context_idx, target_idx) in enumerate(zip(context_idxs, target_idxs, strict=True)):
            context_embeddings = self.projector(self.context_encoder(videos, keep_idx=context_idx))  # [B, K, P]
            prediction = self.predictor(context_embeddings, Positions(context_idx, target_idx, mask_index))
            target = gather_tokens(normalized_target, target_idx)  # [B, M, P]

            prediction_losses.append(self.prediction_loss(prediction, target))
            penalized.append(context_embeddings)

        penalties = []
        if self.regularizer is not None:
            if self.regularize_target:
                penalized.append(target_embeddings)
            # one mean-pooled embedding per video, so the penalty is about spread across the batch.
            penalties = [self.regularizer(embeddings.mean(dim=1), step) for embeddings in penalized]
        return losses.combine(prediction_losses, penalties, self.regularizer_weight)
