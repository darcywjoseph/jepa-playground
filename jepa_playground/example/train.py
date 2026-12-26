"""A small JEPA on images, which predicts the target encoder's embeddings of masked tokens from the visible ones.

Usage:
    jepa-playground train jepa_playground/example/config.yaml optimization.lr=3e-4
"""

from collections.abc import Sequence
from typing import Any

import torch
from torch.utils.data import DataLoader

from jepa_playground import components, losses, training, variants
from jepa_playground.data import images
from jepa_playground.encoder import gather_tokens
from jepa_playground.jepa import JEPA
from jepa_playground.predictor import Positions
from jepa_playground.views import Batch, Mask


class Model(JEPA):
    """The loss is written out here. JEPA holds the parts, moves the target encoder and measures the diagnostics.

    The diagnostics call predict and compare too. Change there, not in forward, what the predictor is given and how a
    prediction is scored, or they go on measuring the old way.
    """

    def predict(self, context: torch.Tensor, positions: Positions) -> torch.Tensor:
        """Returns the predictions [B, M, D] at positions.target_idx from the context [B, K, D]."""

        return self.predictor(context, positions)

    def compare(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Returns the loss of a prediction, a scalar."""

        return self.prediction_loss(prediction, target)

    def forward(self, inputs: torch.Tensor, masks: Sequence[Mask], step: int = 0) -> dict[str, torch.Tensor]:
        """Returns the "loss" of a batch of images [B, 3, H, W], and its two parts if there is a regulariser."""

        # targets come from the whole image. With loss.target=ema this encoder is a moving average of the context's.
        target_tokens = self.evaluation_projector(self.evaluation_encoder(inputs))  # [B, N, D]
        if not self.target.gradient:
            target_tokens = target_tokens.detach()
        targets = self.target_normalization(target_tokens)
        self.keep_comparison(target_tokens, targets, masks)  # only for the diagnostics

        prediction_losses, penalties = [], []
        for mask_index, (context_idx, target_idxs) in enumerate(masks):
            context = self.projector(self.context_encoder(inputs, keep_idx=context_idx))  # [B, K, D]
            for target_idx in target_idxs:
                prediction = self.predict(context, Positions(context_idx, target_idx, mask_index))  # [B, M, D]
                prediction_losses.append(self.compare(prediction, gather_tokens(targets, target_idx)))
            if self.regularizer is not None:
                penalties.append(self.regularizer(context.mean(dim=1), step))
        if self.regularizer is not None and self.regularize_target:
            penalties.append(self.regularizer(target_tokens.mean(dim=1), step))
        return losses.combine(prediction_losses, penalties, self.regularizer_weight)


def build(
    config: dict[str, Any], device: torch.device, phase: str | None = None
) -> tuple[Model, torch.optim.Optimizer, DataLoader, int]:
    """Returns the model, its optimiser, the loader of masked training images and the number of classes."""

    encoder = components.build_encoder(config["model"])
    view_maker = components.build_views(config["views"], encoder.grid_size)
    projector = components.build_projector(config["model"])
    predictor = components.build_predictor(config["model"], encoder, num_mask_tokens=view_maker.num_masks)
    model = Model(encoder, predictor, projector=projector, **components.build_loss(config["loss"])).to(device)

    train_set = images.load_augmented(config)
    loader = training.train_loader(view_maker.wrap(train_set.dataset), config["data"], view_maker)
    # a module you add to the model is only trained if its trained_parts returns it.
    optimizer = training.build_optimizer(device, *model.trained_parts().values())
    return model, optimizer, loader, train_set.num_classes


def training_step(model: Model, batch: Batch, step: int) -> dict[str, torch.Tensor]:
    """Returns {"loss": the scalar to backpropagate, and any others to log}."""

    return model(batch.inputs, batch.masks, step)


def train(config: dict[str, Any]) -> Model:
    """Trains in the config's run directory, resuming from its checkpoint if run.resume is set."""

    device, settings, path = training.start(config)
    model, optimizer, loader, num_classes = build(config, device)
    optimization = config["optimization"]
    total_steps = training.total_steps(config, loader)
    warmup_steps = training.warmup_steps(total_steps, optimization["warmup_fraction"])

    def schedule(step: int) -> tuple[float, float, float]:
        learning_rate, weight_decay = training.set_cosine_schedule(
            optimizer, optimization, step, total_steps, warmup_steps
        )
        momentum = training.linear_schedule(step, total_steps, *optimization["ema"])
        return learning_rate, weight_decay, momentum

    # the loop I-JEPA and V-JEPA use: it optimises, moves the target encoder, logs, evaluates and saves checkpoints.
    # A method that predicts something other than masked tokens writes its own, as jepa_playground/variants/lejepa does.
    training.train_masked(
        config,
        path,
        device,
        settings,
        model,
        optimizer,
        loader,
        num_classes,
        training_step,
        images.load_split,
        schedule,
    )
    return model


def check(config: dict[str, Any]) -> None:
    """Raises ValueError, in one line, for data settings, views, a predictor or a regulariser input that cannot work."""

    images.check(config)
    components.check_masks(config)
    components.check_regularizer_input(config["loss"])


# the name is this module's import path, which is what `variant` in the config must be.
variants.register(__name__, variants.Method(build, training_step, images.load_split, check=check, train=train))

if __name__ == "__main__":
    training.main(__doc__)
