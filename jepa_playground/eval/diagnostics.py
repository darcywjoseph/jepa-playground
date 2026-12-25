"""What a run logs to show how training goes wrong, principal components, and eval mode for a model."""

import contextlib
import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from jepa_playground import losses


@contextlib.contextmanager
def eval_mode(model: nn.Module) -> Iterator[None]:
    """Puts a model in eval mode and, at the end, gives each of its modules the mode it had."""

    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, mode in modes:
            module.training = mode


@contextlib.contextmanager
def state_kept(model: nn.Module, device: torch.device) -> Iterator[None]:
    """Puts back, at the end, the random state and the model's buffers, such as the statistics of batch norms."""

    buffers = [(buffer, buffer.clone()) for buffer in model.buffers()]
    accelerators = [] if device.type == "cpu" else [device]
    with torch.random.fork_rng(accelerators, device_type=device.type):
        try:
            yield
        finally:
            for buffer, value in buffers:
                buffer.copy_(value)


def feature_std(features: torch.Tensor) -> tuple[float, float]:
    """Returns the (mean, minimum) over dimensions of each dimension's standard deviation across the N rows."""

    std = features.std(dim=0)  # [D]
    return std.mean().item(), std.min().item()


def effective_rank(features: torch.Tensor) -> float:
    """Returns RankMe (arXiv 2210.02885, equations 1 and 2) of [N, D] features, computed on the CPU.

    Returns:
        About k for rank k with equal singular values, 1 for identical rows, 0.0 for an all-zero matrix.
    """

    if not features.isfinite().all():
        return math.nan  # LAPACK can raise on these
    # CPU: svdvals is slow or missing on MPS. float64: the product below squares the range of the singular values.
    features = features.detach().cpu().double()
    if len(features) > 10 * features.size(1):
        # seven times faster on the tokens of a batch, and only loses values under 1e-8 of the largest.
        singular_values = torch.linalg.eigvalsh(features.T @ features).clamp_min(0).sqrt()
    else:
        singular_values = torch.linalg.svdvals(features)
    total = singular_values.sum()
    if total == 0:
        return 0.0
    return torch.special.entr(singular_values / total + 1e-7).sum().exp().item()


@torch.no_grad()
def collapse_metrics(
    model: Any,
    inputs: Sequence[torch.Tensor],
    batch_size: int,
    device: torch.device,
    pooled: dict[str, torch.Tensor] | None = None,
) -> dict[str, float]:
    """Measures collapse of each representation the model makes of inputs, in eval mode and mean-pooled over tokens.

    Args:
        model: its `representations(*inputs)` gives, by the prefix of their metrics, tokens [B, N, D], or [B, T, D] or
            [B, T, N, D] for a world model: "" for what evaluation uses, "context_encoder_" for the encoder being
            trained if that is another one, and "prediction_" for what a predictor outputs.
        inputs: what `representations` takes, each [B, ...] on any device. Use the same ones at every step, so that
            only the model moves the numbers, and at least 2 * D of them: rankme cannot exceed their number and reads
            low near it.
        batch_size: how many inputs to encode at once.
        device: where the model lives.
        pooled: filled with the pooled features [B, D] of each representation, by its prefix.

    Returns:
        For each representation, under its prefix:
        "feature_std": standard deviation over the batch, averaged over the D dimensions. VICReg's
            variance term holds this standard deviation up.
        "feature_std_min": the smallest of those D standard deviations.
        "rankme": RankMe of the pooled features [B, D], not centred, from 1 to min(B, D).
        "token_rankme": RankMe of all the tokens [B * N, D]. The same as rankme if `encode` gives one token.
    """

    with eval_mode(model):
        made = [
            {
                name: tokens.float().cpu()
                for name, tokens in model.representations(*(x.to(device) for x in batch)).items()
            }
            for batch in zip(*(x.split(batch_size) for x in inputs), strict=True)
        ]
    metrics: dict[str, float] = {}
    for prefix in made[0]:
        tokens = torch.cat([batch[prefix] for batch in made]).flatten(1, -2)  # [B, N, D]
        features = tokens.mean(dim=1)
        if pooled is not None:
            pooled[prefix] = features
        std, std_min = feature_std(features)
        metrics |= {
            f"{prefix}feature_std": std,
            f"{prefix}feature_std_min": std_min,
            f"{prefix}rankme": effective_rank(features),
            f"{prefix}token_rankme": effective_rank(tokens.flatten(0, 1)),
        }
    return metrics


def gradient_norms(parts: Mapping[str, nn.Module]) -> dict[str, float]:
    """Returns "<part>_grad_norm", the L2 norm of all gradients of a part together, for each part that trains."""

    norms = {}
    for name, part in parts.items():
        trained = [parameter for parameter in part.parameters() if parameter.requires_grad]
        if trained:
            gradients = [parameter.grad for parameter in trained if parameter.grad is not None]
            norms[f"{name}_grad_norm"] = nn.utils.get_total_norm(gradients).item()
    return norms


def blocks(parts: Mapping[str, nn.Module]) -> dict[str, nn.Module]:
    """Returns what the module lists of each part hold as "<part>_block_<i>", with i counted from the part's input."""

    return {
        f"{name}_block_{index}": block
        for name, part in parts.items()
        for index, block in enumerate(
            block for module in part.modules() if isinstance(module, nn.ModuleList) for block in module
        )
    }


def loss_term_gradient_norms(
    loss: torch.Tensor, terms: Mapping[str, torch.Tensor], parts: Mapping[str, nn.Module]
) -> dict[str, float]:
    """Measures how hard each term of the loss pulls on each part. Takes a backward pass per term and keeps the graph.

    Args:
        loss: a sum of terms, each times a weight.
        terms: the terms before their weights. Those the loss does not depend on are left out.

    Returns:
        "<term>_<part>_grad_norm", what `gradient_norms` would give if the loss were that term times its weight, for
        each part the term reaches.
    """

    terms = {name: term for name, term in terms.items() if term.requires_grad}
    if not terms:
        return {}
    weights = torch.autograd.grad(loss, list(terms.values()), retain_graph=True, allow_unused=True)
    trained = [parameter for part in parts.values() for parameter in part.parameters() if parameter.requires_grad]
    norms = {}
    for (term, value), weight in zip(terms.items(), weights, strict=True):
        if weight is None:
            continue
        found = torch.autograd.grad(value, trained, weight, retain_graph=True, allow_unused=True)
        gradients = {parameter: g for parameter, g in zip(trained, found, strict=True) if g is not None}
        for name, part in parts.items():
            reached = [gradients[parameter] for parameter in part.parameters() if parameter in gradients]
            if reached:
                norms[f"{term}_{name}_grad_norm"] = nn.utils.get_total_norm(reached).item()
    return norms


@torch.no_grad()
def target_metrics(comparison: losses.Comparison) -> dict[str, float]:
    """Measures the targets of a training step.

    Returns:
        "target_norm": the L2 norm of a target embedding before normalisation, averaged over all of them.
        "normalized_target_norm": the same after it, missing for a method that does not normalise its targets.
        "mean_target_loss": the prediction loss of answering, at every position, the batch's mean target there. A
            predictor that ignores its input ends near it. The mean is the best such answer only for mse. For l1 that
            is the median, and for smooth_l1 another value, so there one can end slightly below mean_target_loss.
    """

    metrics = {"target_norm": comparison.target.norm(dim=-1).mean().item()}
    target = comparison.compared
    if comparison.normalized_target is not None:
        metrics["normalized_target_norm"] = target.norm(dim=-1).mean().item()
    mean = target.mean(dim=0, keepdim=True).expand_as(target)
    return {**metrics, "mean_target_loss": comparison.prediction_loss(mean).item()}


@torch.no_grad()
def relative_distance(module: nn.Module, other: nn.Module) -> float:
    """Returns the L2 distance between the weights of two modules of one shape, over the L2 norm of module's."""

    weights = list(module.parameters())
    apart = [weight - moved for weight, moved in zip(weights, other.parameters(), strict=True)]
    return (nn.utils.get_total_norm(apart) / nn.utils.get_total_norm(weights)).item()


def principal_components(features: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the projection onto the first count principal components and the variance ratio of every component.

    Returns:
        [F, count] float32, zero-padded if D < count, and [min(F, D)] float32.
    """

    centred = features.double() - features.double().mean(dim=0)
    _, singular, directions = torch.linalg.svd(centred, full_matrices=False)
    variance = singular.square()
    shares = variance / variance.sum() if variance.sum() > 0 else variance
    projected = centred @ directions[:count].T
    return F.pad(projected, (0, count - projected.size(1))).float(), shares.float()
