"""LeWM: an encoder and an action-conditioned predictor trained together, kept from collapsing by SIGReg."""

from collections.abc import Callable

import torch
from torch import nn

from jepa_playground import losses, regularizers
from jepa_playground.data import normalised


class LeWM(nn.Module):
    """LeWM. Its latent is one vector per frame: the encoder's class token after a projector."""

    action_mean: torch.Tensor
    action_std: torch.Tensor
    comparison: losses.Comparison

    def __init__(
        self,
        encoder: nn.Module,
        projector: nn.Module,
        predictor: nn.Module,
        action_dimension: int,
        history_size: int = 3,
        regularizer: Callable[[torch.Tensor, int], torch.Tensor] | None = regularizers.sigreg,
        regularizer_weight: float = 0.09,
        *,
        action_block: int,
    ) -> None:
        """
        Args:
            encoder: maps images [B, C, H, W] to tokens [B, 1 + N, D], the class token first.
            projector: maps the class token [B, D] to the latent [B, D].
            predictor: predicts the next latent of each step from latents and a conditioning, which is the actions
                normalised; see jepa_playground.predictor.
            action_dimension: A, the width of one step's action: the environment's action times action_block.
            history_size: how many of the latest steps the predictor sees.
            regularizer: scalar penalty on one time step's latents; see jepa_playground.regularizers.
            regularizer_weight: lambda. The loss is prediction loss + lambda * penalty.
            action_block: how many environment actions one step holds, the frameskip of the training windows.

        Raises:
            ValueError: if the encoder has no class token.
        """

        super().__init__()
        if getattr(encoder, "class_token", None) is None:
            raise ValueError("LeWM's latent is the encoder's class token. Build the encoder with class_token=True.")
        self.history_size = history_size
        self.action_block = action_block
        self.regularizer = regularizer
        self.regularizer_weight = regularizer_weight
        self.encoder = encoder
        self.projector = projector
        self.predictor = predictor
        # the mean and spread of the training data's actions; set when the data is loaded and saved with the model.
        self.register_buffer("action_mean", torch.zeros(action_dimension))
        self.register_buffer("action_std", torch.ones(action_dimension))

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """frames [B, T, 3, H, W], uint8 or already normalised -> latents [B, T, D]."""

        frames = normalised(frames)
        latents: torch.Tensor = self.projector(self.encoder(frames.flatten(0, 1))[:, 0])
        return latents.unflatten(0, frames.shape[:2])

    def predict(self, latents: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Returns the predicted next latent of each step, [B, T, D].

        Args:
            latents: [B, T, D] with T at most history_size.
            actions: [B, T, A] in environment units. A step with no action (NaN) counts as the mean one.
        """

        conditioning = ((actions - self.action_mean) / self.action_std).nan_to_num(0.0)
        predicted: torch.Tensor = self.predictor(latents, conditioning=conditioning)
        return predicted

    def latent_loss(
        self, latents: torch.Tensor, actions: torch.Tensor, states: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The prediction loss of windows whose frames are encoded already.

        Args:
            latents: [B, T, D] with T at most history_size + 1.
            actions: the action taken at each step but the last, in environment units, [B, T - 1, A].
            states: unused; LeWM predicts from pixels alone.
        """

        predicted = self.predict(latents[:, :-1], actions)
        return (predicted - latents[:, 1:]).square().mean()

    def representations(self, frames: torch.Tensor, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Returns the tokens `diagnostics.collapse_metrics` measures.

        Args:
            frames: [B, T, 3, H, W] with T at most history_size.
            actions: [B, T, A] in environment units.
        """

        latents = self.encode(frames)
        return {"": latents, "prediction_": self.predict(latents, actions)}

    def trained_parts(self) -> dict[str, nn.Module]:
        """Returns the modules that gradients train, by the name their gradient norm is logged under."""

        return {"encoder": self.encoder, "projector": self.projector, "predictor": self.predictor}

    def forward(self, frames: torch.Tensor, actions: torch.Tensor, step: int = 0) -> dict[str, torch.Tensor]:
        """Computes the loss for a batch of windows.

        Args:
            frames: [B, T, 3, H, W] with T = history_size + 1.
            actions: [B, T, A] in environment units; action t is taken at frame t.
            step: the optimiser step, passed to the regulariser.

        Returns:
            {"loss": scalar to backpropagate, "prediction_loss": squared error of each step's predicted next latent,
            "regularizer_loss": the penalty, averaged over time steps}. Without a regulariser there is only "loss".
        """

        history = self.history_size
        if frames.size(1) != history + 1:
            raise ValueError(
                f"the windows have {frames.size(1)} steps, but a history of {history} is trained on {history + 1}: "
                "the history and the step that follows it."
            )
        latents = self.encode(frames)
        prediction_loss = self.latent_loss(latents, actions[:, :history])
        target = latents[:, 1:].detach().float()
        self.comparison = losses.Comparison(target, None, lambda prediction: (prediction - target).square().mean())
        if self.regularizer is None:
            return {"loss": prediction_loss}

        regularizer_loss = torch.stack([self.regularizer(at_step, step) for at_step in latents.unbind(dim=1)]).mean()
        return {
            "loss": prediction_loss + self.regularizer_weight * regularizer_loss,
            "prediction_loss": prediction_loss,
            "regularizer_loss": regularizer_loss,
        }

    def rollout(self, latents: torch.Tensor, actions: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
        """Imagines the latents that follow each action sequence, feeding every prediction back in.

        Only the last frame seen is used: the actions that led to it are not given, and the predictor needs them.

        Args:
            latents: latents of the frames seen so far, [B, T0, D].
            actions: candidate sequences in environment units, [B, S, H, A].
            state: unused; LeWM predicts from pixels alone.

        Returns:
            The predicted latent after each action, [B, S, H, D].
        """

        samples, horizon = actions.shape[1:3]
        plans = actions.flatten(0, 1)  # [B * S, H, A]
        imagined = latents[:, None, -1:].expand(-1, samples, -1, -1).flatten(0, 1)  # [B * S, 1, D]
        for h in range(horizon):
            first = max(0, h + 1 - self.history_size)
            predicted = self.predict(imagined[:, first:], plans[:, first : h + 1])[:, -1:]
            imagined = torch.cat([imagined, predicted], dim=1)
        return imagined[:, 1:].unflatten(0, (-1, samples))

    def cost(self, predicted: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """Squared distance between the last predicted latent and the goal's.

        Args:
            predicted: [B, S, H, D], from rollout.
            goal: the latent of each goal frame, [B, D].

        Returns:
            [B, S].
        """

        return (predicted[:, :, -1] - goal[:, None]).square().sum(dim=-1)


def from_official(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Renames the weights of a checkpoint published by the LeWM authors to this model's names.

    The action statistics are not in such a checkpoint; they come from the data it was trained on.
    """

    converted: dict[str, torch.Tensor] = {}
    hf = "encoder.encoder.layer."
    renames = {
        "attention.output.dense": "attention.project",
        "intermediate.dense": "mlp.0",
        "output.dense": "mlp.2",
        "layernorm_before": "norm1",
        "layernorm_after": "norm2",
    }
    for key, value in state.items():
        if key.startswith(hf):
            block, rest = key[len(hf) :].split(".", 1)
            if rest.startswith("attention.attention."):
                continue  # the queries, keys and values are joined below
            part, kind = rest.rsplit(".", 1)
            converted[f"encoder.blocks.{block}.{renames[part]}.{kind}"] = value
        elif key.startswith("action_encoder."):
            layer = {"patch_embed": 0, "embed.0": 1, "embed.2": 3}[key[len("action_encoder.") :].rsplit(".", 1)[0]]
            # the first layer is a convolution over one step, which is a linear layer.
            name = f"predictor.conditioning_encoder.{layer}.{key.rsplit('.', 1)[1]}"
            converted[name] = value.squeeze(-1) if layer == 0 else value
        elif key.startswith(("projector.net.", "pred_proj.net.")):
            mlp, _, number, kind = key.split(".")
            name = {"projector": "projector.mlp", "pred_proj": "predictor.output_projection.mlp"}[mlp]
            # the last linear layer is 3 there and 4 here, where a dropout follows the activation.
            converted[f"{name}.{'4' if number == '3' else number}.{kind}"] = value
        elif key == "predictor.pos_embedding":
            converted["predictor.transformer.pos_embedding"] = value
        elif not key.startswith("encoder."):
            converted[key.replace(".net.", ".")] = value

    depth = 1 + max(int(key[len(hf) :].split(".")[0]) for key in state if key.startswith(hf))
    for index in range(depth):
        for kind in ("weight", "bias"):
            parts = [state[f"{hf}{index}.attention.attention.{name}.{kind}"] for name in ("query", "key", "value")]
            converted[f"encoder.blocks.{index}.attention.qkv.{kind}"] = torch.cat(parts)
    positions = state["encoder.embeddings.position_embeddings"]
    # the published encoder adds a position to its class token; here the class token carries it.
    converted["encoder.class_token"] = state["encoder.embeddings.cls_token"] + positions[:, :1]
    converted["encoder.position_embedding"] = positions[:, 1:]
    for kind in ("weight", "bias"):
        converted[f"encoder.patch_embedding.projection.{kind}"] = state[
            f"encoder.embeddings.patch_embeddings.projection.{kind}"
        ]
        converted[f"encoder.norm.{kind}"] = state[f"encoder.layernorm.{kind}"]
    return converted
