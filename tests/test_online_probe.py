"""The online linear probe and kNN check on their own; tests/test_resume.py runs them inside I-JEPA training."""

import torch
from torch import nn
from torch.utils.data import TensorDataset

from jepa_playground.eval import online

CPU = torch.device("cpu")
# four classes, each a scaled one-hot feature: linearly separable and each its own nearest neighbour.
FEATURES, LABELS = 3 * torch.eye(4).repeat(8, 1), torch.arange(4).repeat(8)


def test_the_probe_starts_at_chance_learns_separable_features_and_leaves_the_global_rng_alone() -> None:
    before = torch.get_rng_state()

    probe = online.OnlineProbe(4, 4, lr=0.1, device=CPU)
    accuracies = [probe.step(FEATURES, LABELS)[1].item() for _ in range(20)]

    assert accuracies[0] == 0.25 and accuracies[-1] == 1.0
    assert torch.equal(torch.get_rng_state(), before)


def test_knn_check_scores_an_encoders_features_and_leaves_the_global_rng_alone() -> None:
    dataset = TensorDataset(FEATURES[:, None, :], LABELS)  # [N, 1 token, D]
    before = torch.get_rng_state()

    accuracy = online.knn_check(nn.Identity(), dataset, dataset, batch_size=8, device=CPU)

    assert accuracy == 1.0
    assert torch.equal(torch.get_rng_state(), before)
