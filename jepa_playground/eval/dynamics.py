"""Metrics of how a latent space moves over an episode, read from cached latents of frames."""

import math

import torch
from torch import Tensor


def fit_probe(features: Tensor, targets: Tensor, fit: Tensor, ridge: float) -> Tensor:
    """Fits ridge regression on the rows where fit is true and returns predictions for all rows.

    Args:
        features: [F, D], standardised using the fitted rows.
        targets: [F, ...].
        fit: [F] bool, at least two true.
        ridge: weight penalty. The bias is not penalised.

    Returns:
        [F, ...] float32.
    """

    x = features.double()
    mean, std = x[fit].mean(dim=0), x[fit].std(dim=0).clamp(min=1e-8)
    x = torch.cat([(x - mean) / std, torch.ones(len(x), 1, dtype=torch.float64)], dim=1)
    penalty = ridge * torch.eye(x.size(1), dtype=torch.float64)
    penalty[-1, -1] = 0
    weights = torch.linalg.solve(x[fit].T @ x[fit] + penalty, x[fit].T @ targets[fit].flatten(1).double())
    return (x @ weights).float().reshape(targets.shape)


def r_squared(predicted: Tensor, true: Tensor) -> Tensor:
    """Returns R² per column of true [N, K], or per column over its C coordinates of [N, K, C]. NaN if constant."""

    true, predicted = (values.double().reshape(*values.shape[:2], -1) for values in (true, predicted))
    residual = (predicted - true).square().sum(dim=(0, 2))
    total = (true - true.mean(dim=0)).square().sum(dim=(0, 2))
    varies = (true != true[0]).any(dim=(0, 2))
    return torch.where(varies, 1 - residual / total, torch.nan)


def _pairs(episode: Tensor, gap: int) -> Tensor:
    """Returns the rows i [P] whose row i + gap is in the same episode, given the episode [F] of each row."""

    if gap < 1:
        raise ValueError(f"rows are {gap} apart; give a stride and an offset of at least 1.")
    return (episode[:-gap] == episode[gap:]).nonzero().flatten()


def _ranks(values: Tensor) -> Tensor:
    """Returns the rank from 1 of each entry within its row of [G, N] values, ties given their mean rank.

    A NaN entry is left out of the ranks of the others; its own rank is meaningless.
    """

    below = (values[:, None, :] < values[:, :, None]).sum(dim=2)
    equal = (values[:, None, :] == values[:, :, None]).sum(dim=2)
    return below + (equal + 1) / 2


def _transitions(action: Tensor, episode: Tensor, stride: int) -> tuple[Tensor, Tensor]:
    """Returns the first rows [P] of the transitions stride rows apart whose actions hold no NaN, and those actions.

    Returns:
        [P] long and [P, stride * A] float64, the action rows i .. i + stride - 1 side by side.
    """

    first = _pairs(episode, stride)
    actions = action.double()[first[:, None] + torch.arange(stride)].flatten(1)
    keep = ~actions.isnan().any(dim=1)
    return first[keep], actions[keep]


def distance_alignment(latents: Tensor, state: Tensor, episode: Tensor, test: Tensor, offset: int) -> float:
    """Returns the mean over test goals of the Spearman correlation of latent and state distances to the goal.

    Each test frame is a goal; the frames up to offset rows before it in its episode are the candidates, so this
    says whether the latent orders candidates by distance to a goal the way the state does, as a planner needs.
    It uses the token-averaged latent and Euclidean distance, not the model's own cost, and treats angles as plain
    numbers, so a wrap-around counts as far.

    Args:
        latents: [F, D].
        state: [F, K], each column divided by its standard deviation over all rows; constant columns are dropped.
        episode: [F], the rows of an episode contiguous and in time order.
        test: [F] bool, the frames to score.
        offset: how many rows before a goal its candidates reach.

    Returns:
        NaN if no goal has 3 candidates with distances that vary in both spaces.
    """

    if offset < 1:
        raise ValueError(f"offset is {offset}; give an offset of at least 1.")
    z, s = latents.double(), state.double()
    std = s.std(dim=0)
    s = s[:, std > 0] / std[std > 0]
    latent_distance = torch.full((len(z), offset), torch.nan, dtype=torch.float64)  # [F, offset], indexed by goal row
    state_distance = latent_distance.clone()
    for gap in range(1, offset + 1):
        first = _pairs(episode, gap)
        latent_distance[first + gap, gap - 1] = (z[first + gap] - z[first]).norm(dim=1)
        state_distance[first + gap, gap - 1] = (s[first + gap] - s[first]).norm(dim=1)

    latent_distance, state_distance = latent_distance[test], state_distance[test]
    valid = ~latent_distance.isnan()
    count = valid.sum(dim=1, keepdim=True)

    def centred(ranks: Tensor) -> Tensor:
        ranks = ranks.where(valid, 0)
        return (ranks - ranks.sum(dim=1, keepdim=True) / count.clamp(min=1)).where(valid, 0)

    a, b = centred(_ranks(latent_distance)), centred(_ranks(state_distance))
    spread_a, spread_b = a.square().sum(dim=1), b.square().sum(dim=1)
    kept = (count[:, 0] >= 3) & (spread_a > 0) & (spread_b > 0)
    if not kept.any():
        return math.nan
    return float(((a * b).sum(dim=1)[kept] / (spread_a[kept] * spread_b[kept]).sqrt()).mean())


def linear_dynamics(latents: Tensor, action: Tensor, episode: Tensor, test: Tensor, stride: int, ridge: float) -> float:
    """Returns the skill on test transitions of a ridge fit of z' - z = A z + B a + c on train transitions.

    The skill is against the better of two guesses, copying the last latent and the mean latent, so a latent that
    barely moves and frames in random order both score about 0. A low score means the latent's steps are not linear
    in latent and action, not that no model could predict them.

    Args:
        latents: [F, D].
        action: [F, A], the action taken at each frame; a transition with a NaN action is dropped.
        episode: [F], the rows of an episode contiguous and in time order.
        test: [F] bool, the frames to score; the rest are fitted.
        stride: rows per model step; a transition is (i, i + stride) with the actions of rows i .. i + stride - 1.
        ridge: weight penalty of the fit.

    Returns:
        1 - sum of squared residuals / the smaller guess's sum of squared errors, over every dimension. NaN with
        fewer than 2 train transitions, no test transition or a guess that is exact.
    """

    first, actions = _transitions(action, episode, stride)
    z = latents.double()[first]
    change = latents.double()[first + stride] - z
    scored = test[first]
    if (~scored).sum() < 2 or not scored.any():
        return math.nan
    predicted = fit_probe(torch.cat([z, actions], dim=1), change, ~scored, ridge).double()[scored]
    after = (z + change)[scored]
    guess = torch.minimum(change[scored].square().sum(), (after - after.mean(dim=0)).square().sum())
    if guess == 0:
        return math.nan
    return float(1 - (predicted - change[scored]).square().sum() / guess)


def inverse_dynamics(
    latents: Tensor, action: Tensor, episode: Tensor, test: Tensor, stride: int, ridge: float
) -> float:
    """Returns the mean R² on test transitions of a ridge fit of the action from z and z' on train transitions.

    A low score means the action is not linear in the two latents, or the latent does not see what the action moved.

    Args:
        latents: [F, D].
        action: [F, A], the action taken at each frame; a transition with a NaN action is dropped.
        episode: [F], the rows of an episode contiguous and in time order.
        test: [F] bool, the frames to score; the rest are fitted.
        stride: rows per model step; a transition is (i, i + stride) with the actions of rows i .. i + stride - 1.
        ridge: weight penalty of the fit.

    Returns:
        The mean over the stride * A action columns that vary on the test transitions. NaN with fewer than 2 train
        transitions or no such column.
    """

    first, actions = _transitions(action, episode, stride)
    scored = test[first]
    if (~scored).sum() < 2 or not scored.any():
        return math.nan
    pair = torch.cat([latents[first], latents[first + stride]], dim=1)
    scores = r_squared(fit_probe(pair, actions, ~scored, ridge)[scored], actions[scored])
    scores = scores[~scores.isnan()]
    return float(scores.mean()) if len(scores) else math.nan


def straightness(latents: Tensor, episode: Tensor, test: Tensor, stride: int) -> float:
    """Returns the mean cosine between successive steps z[i + s] - z[i] and z[i + 2s] - z[i + s] of test frames.

    1 on a straight path, about -0.5 for frames drawn independently (Hénaff, Goris and Simoncelli 2019, "Perceptual
    straightening of natural videos"). A step of length zero is skipped.

    Args:
        latents: [F, D].
        episode: [F], the rows of an episode contiguous and in time order.
        test: [F] bool, the frames to score.
        stride: s, rows per model step.

    Returns:
        NaN if no test episode has three frames stride rows apart with both steps of nonzero length.
    """

    first = _pairs(episode, 2 * stride)
    first = first[test[first]]
    z = latents.double()
    before, after = z[first + stride] - z[first], z[first + 2 * stride] - z[first + stride]
    lengths = before.norm(dim=1) * after.norm(dim=1)
    moved = lengths > 0
    if not moved.any():
        return math.nan
    return float(((before * after).sum(dim=1)[moved] / lengths[moved]).mean())


def smoothness(latents: Tensor, episode: Tensor, test: Tensor, stride: int) -> float:
    """Returns 1 - mean squared step length / twice the total variance of the test latents.

    About 0 for frames in random order, near 1 for a latent that barely moves between steps (the slowness of
    Wiskott and Sejnowski 2002, "Slow feature analysis"). A collapsed latent that barely moves also scores near 1.

    Args:
        latents: [F, D].
        episode: [F], the rows of an episode contiguous and in time order.
        test: [F] bool, the frames to score.
        stride: rows per model step.

    Returns:
        NaN with no test step or test latents that never vary.
    """

    first = _pairs(episode, stride)
    first = first[test[first]]
    z = latents.double()
    if not len(first) or (variance := z[test].var(dim=0).sum()) == 0:
        return math.nan
    return float(1 - (z[first + stride] - z[first]).square().sum(dim=1).mean() / (2 * variance))
