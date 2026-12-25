"""V-JEPA (Video-JEPA): context encoder, target encoder + predictor."""

import torch
from torch.nn import functional as F

from jepa_playground.encoder import gather_tokens
from jepa_playground.jepa import JEPA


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
            {"loss": scalar to backpropagate}: the prediction loss between predictions and layer-normed targets,
            averaged over every element of a mask type, then over mask types. The shipped configs use L1. With a
            regulariser, "loss" also holds its weighted penalty, and "prediction_loss" and "regularizer_loss"
            (unweighted, averaged over mask types) hold the two parts.
        """

        with torch.set_grad_enabled(self.target.gradient and torch.is_grad_enabled()):
            target_embeddings = self.evaluation_projector(self.evaluation_encoder(videos))  # [B, N, P]
            target_embeddings = F.layer_norm(target_embeddings, (target_embeddings.size(-1),))

        prediction_losses, penalties = [], []
        # masks may be different sizes so each gets its own context + predictor pass.
        for mask_index, (context_idx, target_idx) in enumerate(zip(context_idxs, target_idxs, strict=True)):
            context_embeddings = self.projector(self.context_encoder(videos, keep_idx=context_idx))  # [B, K, P]
            prediction = self.predictor(context_embeddings, context_idx, target_idx, mask_index)
            target = gather_tokens(target_embeddings, target_idx)  # [B, M, P]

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
