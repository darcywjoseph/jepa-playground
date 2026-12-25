"""I-JEPA (Image-JEPA): context encoder, target encoder + predictor."""

import torch

from jepa_playground import losses
from jepa_playground.encoder import gather_tokens
from jepa_playground.jepa import JEPA
from jepa_playground.predictor import Positions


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
            {"loss": scalar to backpropagate}: the prediction loss between predictions and normalised targets. The
            shipped config's smooth L1 follows the official code. The paper (equation 1) states a squared L2 distance,
            which is mse. With a regulariser, "loss" also holds its weighted penalty, and "prediction_loss" and
            "regularizer_loss" (unweighted) hold the two parts.
        """

        with torch.set_grad_enabled(self.target.gradient and torch.is_grad_enabled()):
            # target embeddings – target encoder is given the whole image
            target_embeddings = self.evaluation_projector(self.evaluation_encoder(images))  # [B, N, P]
            normalized_target = self.target_normalization(target_embeddings)
        self.keep_comparison(target_embeddings, normalized_target, target_idxs)

        # context encoder sees only the visible patches
        context_embeddings = self.projector(self.context_encoder(images, keep_idx=context_idx))  # [B, K, P]

        # predictor predicts every target block in a single predictor call. (stacked them along B dim)
        # parallelised version of applying predictor every time
        num_blocks = len(target_idxs)
        all_target_idx = torch.cat(target_idxs, dim=0)
        prediction = self.predictor(
            context_embeddings.repeat(num_blocks, 1, 1), Positions(context_idx.repeat(num_blocks, 1), all_target_idx)
        )
        target = torch.cat([gather_tokens(normalized_target, idx) for idx in target_idxs], dim=0)

        penalties = []
        if self.regularizer is not None:
            penalized = [context_embeddings, target_embeddings] if self.regularize_target else [context_embeddings]
            # one mean-pooled embedding per image, so the penalty is about spread across the batch.
            penalties = [self.regularizer(embeddings.mean(dim=1), step) for embeddings in penalized]
        return losses.combine([self.prediction_loss(prediction, target)], penalties, self.regularizer_weight)
