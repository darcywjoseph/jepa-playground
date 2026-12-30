"""kNN and linear probe accuracy of frozen [N, D] features with integer class labels."""

import math

import torch
import torch.nn.functional as F


def knn_accuracy(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    num_classes: int,
    k: int = 20,
    temperature: float = 0.07,
    chunk_size: int = 1024,
    device: torch.device | None = None,
) -> float:
    """Returns the test accuracy of a vote of the k most cosine-similar train rows, each weighted exp(sim / temp).

    Args:
        k: clamped to the number of train rows.
        chunk_size: test rows compared at a time, so memory stays at [chunk_size, N_train].
        device: where the comparison runs; None keeps the features' device.
    """

    device = device or train_features.device
    train = F.normalize(train_features.to(device).float(), dim=1)
    train_labels = train_labels.to(device)
    k = min(k, len(train))
    correct = 0
    for start in range(0, len(test_features), chunk_size):
        test = F.normalize(test_features[start : start + chunk_size].to(device).float(), dim=1)
        similarity, neighbours = (test @ train.T).topk(k, dim=1)  # [B, k]
        votes = torch.zeros(len(test), num_classes, device=device)
        # take softmax and not exp, which overflows at a low temperature; the vote is the same.
        votes.scatter_add_(1, train_labels[neighbours], (similarity / temperature).softmax(dim=1))
        correct += int((votes.argmax(dim=1) == test_labels[start : start + chunk_size].to(device)).sum())
    return correct / len(test_features)


def linear_probe(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    num_classes: int,
    lrs: tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0),
    weight_decays: tuple[float, ...] = (0.0, 1e-5, 1e-4, 1e-3),
    epochs: int = 100,
    batch_size: int = 1024,
    val_fraction: float = 0.1,
    seed: int = 0,
    device: torch.device | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Trains a linear head per (lr, weight decay) at once and returns the test accuracy of the best one on val.

    Args:
        val_fraction: train rows held out, picked with seed, to choose the head.
        device: where the heads train; None keeps the features' device.
    Returns:
        {"accuracy", "val_accuracy"} of the chosen head, and the {"lr", "weight_decay"} it was trained with.
    Raises:
        ValueError: if val_fraction holds out no train rows or all of them.
    """

    device = device or train_features.device
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(train_features), generator=generator)
    held_out = round(val_fraction * len(order))
    if not 0 < held_out < len(order):
        raise ValueError(
            f"val_fraction {val_fraction} of {len(order)} train rows holds {held_out} out to choose a head."
        )
    val_rows, fit_rows = order[:held_out], order[held_out:]
    x, y = train_features[fit_rows].to(device).float(), train_labels[fit_rows].to(device)
    mean, std = x.mean(dim=0), x.std(dim=0) + 1e-6
    x = (x - mean) / std

    grid = [(lr, weight_decay) for lr in lrs for weight_decay in weight_decays]
    lr = torch.tensor([lr for lr, _ in grid], device=device)[:, None, None]  # [H, 1, 1]
    decay = torch.tensor([weight_decay for _, weight_decay in grid], device=device)[:, None, None]
    weight = torch.zeros(len(grid), x.shape[1], num_classes, device=device, requires_grad=True)  # [H, D, C]
    bias = torch.zeros(len(grid), 1, num_classes, device=device, requires_grad=True)  # [H, 1, C]
    velocities = (torch.zeros_like(weight), torch.zeros_like(bias))

    total_steps = epochs * math.ceil(len(x) / batch_size)
    step = 0
    for _ in range(epochs):
        for rows in torch.randperm(len(x), generator=generator).to(device).split(batch_size):
            logits = torch.baddbmm(bias, x[rows].expand(len(grid), -1, -1), weight)  # [H, B, C]
            # summed over heads, so each head gets the gradient of its own mean loss.
            loss = F.cross_entropy(logits.flatten(0, 1), y[rows].repeat(len(grid)), reduction="sum") / len(rows)
            gradients = torch.autograd.grad(loss, (weight, bias))
            step_lr = lr * 0.5 * (1 + math.cos(math.pi * step / total_steps))
            with torch.no_grad():
                for parameter, gradient, velocity in zip((weight, bias), gradients, velocities, strict=True):
                    velocity.mul_(0.9).add_(gradient + decay * parameter)
                    parameter.sub_(step_lr * velocity)
            step += 1

    @torch.no_grad()
    def accuracy(features: torch.Tensor, labels: torch.Tensor, heads: slice) -> torch.Tensor:
        """Returns the accuracy [H] of each head in heads."""

        inputs = ((features.to(device).float() - mean) / std).expand(len(grid), -1, -1)[heads]
        predictions = torch.baddbmm(bias[heads], inputs, weight[heads]).argmax(dim=2)  # [H, N]
        return (predictions == labels.to(device)).float().mean(dim=1)

    val_accuracy = accuracy(train_features[val_rows], train_labels[val_rows], slice(None))
    best = int(val_accuracy.argmax())
    chosen_lr, chosen_decay = grid[best]
    metrics = {
        "accuracy": accuracy(test_features, test_labels, slice(best, best + 1)).item(),
        "val_accuracy": val_accuracy[best].item(),
    }
    return metrics, {"lr": chosen_lr, "weight_decay": chosen_decay}
