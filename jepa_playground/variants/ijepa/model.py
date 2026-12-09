"""I-JEPA (Image-JEPA): context encoder, target encoder + predictor."""

import torch
from torch.nn import functional as F

from jepa_playground.encoder import gather_tokens
from jepa_playground.jepa import JEPA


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
