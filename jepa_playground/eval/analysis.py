"""State probes, dynamics, surprise and PCA of a world model's latents, written to analysis.json for the viewer."""

import json
import logging
import math
import pathlib
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from jepa_playground import envs, variants
from jepa_playground.config import load_config
from jepa_playground.data.episodes import EpisodeDataset, EpisodeSubset
from jepa_playground.eval import diagnostics, dynamics, latents, world
from jepa_playground.eval.dynamics import fit_probe, r_squared
from jepa_playground.utils import training_utils
from jepa_playground.world_model import WorldModel

logger = logging.getLogger(__name__)

SETTINGS: dict[str, Any] = {
    "env": None,
    "ridge": 1.0,
    "frames": 2000,
    "stride": None,
    "goal_offset": 25,
    "horizons": (1, 16, 32),
    "windows": 500,
    **latents.SETTINGS,
}
COMPONENTS = 3
WRONG_ACTIONS = 8
FILE = "analysis.json"


def principal_components(features: Tensor, count: int) -> tuple[Tensor, Tensor]:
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


def _rounded(values: Tensor) -> list[Any]:
    """Returns values as nested lists rounded to 4 significant digits."""

    if values.ndim > 1:
        return [_rounded(row) for row in values]
    return [float(f"{value:.4g}") for value in values.tolist()]


def analyse(
    columns: dict[str, Tensor],
    column: str,
    names: tuple[str, ...],
    ridge: float,
    frames: int,
    stride: int,
    goal_offset: int,
) -> dict[str, Any]:
    """Fits state probes on train frames, scores them and the dynamics metrics on test frames and runs PCA on all.

    Args:
        columns: output of `latents.run_latents`.
        column: the state column.
        names: one per state entry. Falls back to "<column>_<i>" if the count is wrong.
        frames: max test frames to return, taken at a fixed stride so episodes stay in order.
        stride: rows per model step, for the dynamics metrics.
        goal_offset: how many rows before a goal `dynamics.distance_alignment` looks.

    Returns:
        "column", "names", "r2" (per name, None if constant), "metrics" ("r2" mean, "r2_<name>",
        "effective_rank", "top3_variance", "distance_alignment", "linear_dynamics_r2", "inverse_dynamics_r2",
        "straightness", "smoothness"; a dynamics metric is left out where it cannot be computed, the action ones
        without an "action" column), "variance" (ratio per component) and "frames" ("episode", "step", "state",
        "predicted", "components" per returned frame).

    Raises:
        ValueError: if every state entry is constant on the test frames.
    """

    features, test, state = columns["latents"], columns["test"], columns[column].float()
    if len(names) != state.size(1):
        names = tuple(f"{column}_{index}" for index in range(state.size(1)))
    predicted = fit_probe(features, state, ~test, ridge)
    scores = {
        name: None if score.isnan() else float(score)
        for name, score in zip(names, r_squared(predicted[test], state[test]), strict=True)
    }
    varying = [score for score in scores.values() if score is not None]
    if not varying:
        raise ValueError(f"the {column} column is constant on the test frames.")
    components, shares = principal_components(features, COMPONENTS)

    rows = test.nonzero().flatten()
    rows = rows[:: max(1, math.ceil(len(rows) / frames))]
    metrics = {
        "r2": sum(varying) / len(varying),
        **{f"r2_{name}": score for name, score in scores.items() if score is not None},
        "effective_rank": diagnostics.effective_rank(features),
        "top3_variance": float(shares[:3].sum()),
    }
    episode, action = columns["episode"], columns.get("action")
    found = {"distance_alignment": dynamics.distance_alignment(features, state, episode, test, goal_offset)}
    if action is not None:
        found["linear_dynamics_r2"] = dynamics.linear_dynamics(features, action, episode, test, stride, ridge)
        found["inverse_dynamics_r2"] = dynamics.inverse_dynamics(features, action, episode, test, stride, ridge)
    found["straightness"] = dynamics.straightness(features, episode, test, stride)
    found["smoothness"] = dynamics.smoothness(features, episode, test, stride)
    metrics |= {key: value for key, value in found.items() if not math.isnan(value)}
    return {
        "column": column,
        "names": list(names),
        "r2": scores,
        "metrics": metrics,
        "variance": _rounded(shares),
        "frames": {
            "episode": columns["episode"][rows].tolist(),
            "step": columns["step"][rows].tolist(),
            "state": _rounded(state[rows]),
            "predicted": _rounded(predicted[rows]),
            "components": _rounded(components[rows]),
        },
    }


@torch.no_grad()
def probe_by_horizon(
    model: WorldModel,
    windows: EpisodeDataset,
    columns: dict[str, Tensor],
    column: str,
    horizons: tuple[int, ...],
    ridge: float,
    count: int,
    seed: int,
    device: torch.device,
) -> dict[int, float]:
    """Fits the state probe on the train frames' latents and scores it on latents the model rolled out.

    Args:
        windows: windows of max(horizons) + 1 steps, model.action_block rows apart, from test episodes.
        columns: output of `latents.run_latents`; the probe is fitted on its rows not marked "test".
        column: the state column.
        horizons: how many actions to roll out from a window's first frame before reading the state.
        count: max windows to draw, by seed.

    Returns:
        Per horizon, the R² of the state after that many actions, averaged over the state entries. The error is set
        against the spread of each entry over all test frames, as for the probe of true frames, and not over the
        windows drawn, where it can be far smaller. Empty if no entry varies on the test frames. Every horizon is
        scored on the same windows, so a warning is logged if under half of the test episodes are long enough to
        hold one.
    """

    test = columns["test"]
    long_enough, held_out = len(windows.episode_ids.unique()), len(columns["episode"][test].unique())
    if 2 * long_enough < held_out:
        logger.warning(
            f"the horizons are scored on windows from {long_enough} of {held_out} test episodes, the ones long "
            f"enough to roll out {max(horizons)} steps; give shorter horizons= to score more of them"
        )

    data = world._windows(windows, count, seed, pixel_steps=1)
    first = world._encode(model, data["pixels"], device)
    predicted = world._rollout(model, data, first, device)  # [N, H, ...]
    rolled = predicted[:, [h - 1 for h in horizons]].flatten(0, 1)  # [N * len(horizons), ...]
    rolled = rolled.reshape(len(rolled), -1, rolled.size(-1)).mean(dim=1).float().cpu()
    train = ~test
    state = columns[column][train].float()
    features = torch.cat([columns["latents"][train], rolled])
    targets = torch.cat([state, state.new_zeros(len(rolled), state.size(1))])
    read = fit_probe(features, targets, torch.arange(len(features)) < len(state), ridge)[len(state) :]
    read = read.unflatten(0, (-1, len(horizons))).double()  # [N, len(horizons), K]
    spread = columns[column][test].double().var(dim=0, correction=0)  # [K]
    if not (spread > 0).any():
        return {}
    scores = {}
    for index, horizon in enumerate(horizons):
        error = (read[:, index] - data[column][:, horizon]).square().mean(dim=0)
        scores[horizon] = float((1 - error / spread)[spread > 0].mean())
    return scores


@torch.no_grad()
def surprise(model: WorldModel, windows: EpisodeDataset, count: int, seed: int, device: torch.device) -> float:
    """Measures how often the model is more surprised by a wrong action than by the one taken.

    Surprise is the cost of the model's prediction one step on from a window's first frame against the latent of the
    frame that followed. A wrong action keeps both frames and comes from another drawn window, so a model that ignores
    the action is as surprised by it as by the true one.

    Args:
        windows: windows of 2 steps, model.action_block rows apart, from test episodes.
        count: max windows to draw, by seed. seed also draws the wrong actions.

    Returns:
        The ROC AUC of surprise, taken within each window and averaged over windows: the share of the window's
        wrong actions more surprising than the true one, a tie counting half. Each window gets WRONG_ACTIONS of
        them, or one fewer than the windows if that is less. 0.5 is a model that cannot tell them apart. NaN with
        fewer than 2 windows.
    """

    data = world._windows(windows, count, seed)
    total = len(data["action"])
    wrong = min(WRONG_ACTIONS, total - 1)
    if wrong < 1:
        return math.nan
    latents = world._encode(model, data["pixels"], device)  # [N, 2, ...]
    # shift each window by 1 to N - 1 places, so it never draws its own action.
    shift = torch.randint(1, total, (total, wrong), generator=torch.Generator().manual_seed(seed))
    drawn = torch.cat([torch.arange(total)[:, None], (torch.arange(total)[:, None] + shift) % total], dim=1)
    scores = []
    for index in torch.arange(total).split(max(1, world.BATCH_SIZE // (1 + wrong))):
        state = data["proprio"][index, :1].to(device) if "proprio" in data else None
        actions = data["action"][drawn[index], :1].to(device)  # [n, 1 + wrong, 1, A], the true action first
        cost = model.cost(model.rollout(latents[index, :1], actions, state), latents[index, 1])  # [n, 1 + wrong]
        true, fake = cost[:, :1], cost[:, 1:]
        scores.append((fake > true).float().mean(dim=1) + (fake == true).float().mean(dim=1) / 2)
    return float(torch.cat(scores).mean())


def run_analysis(
    run_dir: pathlib.Path, settings: dict[str, Any] | None = None, device: torch.device | None = None
) -> dict[str, Any]:
    """Runs `analyse`, `probe_by_horizon` and `surprise` on a run's cached latents and writes FILE to run_dir.

    Args:
        settings: overrides SETTINGS. env picks the state column and names; episodes, test_fraction and seed go
            to `latents.run_latents`; stride None is the world model's action_block, and the file holds the number.
            horizons and windows go to `probe_by_horizon`, on the test episodes; a horizon longer than every one
            of them is left out with a warning. windows and seed also go to `surprise`, on the test episodes.
        device: for encoding, if the latents are not cached, and for the world model.

    Returns:
        What FILE holds: "env", "settings" as resolved, and the output of `analyse`, whose metrics gain
        "rollout_r2_h<h>" per horizon kept and "surprise_auc" if the test episodes give 2 or more windows of 2 steps.

    Raises:
        FileNotFoundError: if run_dir has no config.yaml or ckpt.pt.
        ValueError: for an unknown env, a run that is not a world model, data without the state column, a stride
            or goal_offset below 1, or a horizon below 1.
    """

    settings = {**SETTINGS, **(settings or {})}
    if settings["env"] not in envs.ENVS:
        raise ValueError(f"env is {settings['env']!r}; give env= one of: {', '.join(envs.ENVS)}.")
    env = envs.ENVS[settings["env"]]
    columns = latents.run_latents(run_dir, {key: settings[key] for key in latents.SETTINGS}, device)
    if env.state_column not in columns:
        raise ValueError(f"the run's data has no {env.state_column} column, which {settings['env']} needs.")
    horizons = settings["horizons"]
    settings["horizons"] = horizons = (horizons,) if isinstance(horizons, int) else tuple(horizons)
    if not all(isinstance(horizon, int) and horizon >= 1 for horizon in horizons):
        raise ValueError(f"horizons is {horizons!r}; give whole numbers of model steps from 1, such as horizons=1,16.")
    config = load_config(str(run_dir / "config.yaml"), check_shipped=False)
    method = variants.method(config)
    assert method.load_world_model is not None and method.held_out_episodes is not None
    device = device or training_utils.pick_device("auto")
    model = method.load_world_model(config, torch.load(run_dir / "ckpt.pt", map_location="cpu"), device)
    if settings["stride"] is None:
        settings["stride"] = model.action_block
    if not isinstance(settings["stride"], int):
        raise ValueError(f"stride is {settings['stride']!r}; give a whole number of rows, such as stride=5.")
    document = analyse(
        columns,
        env.state_column,
        env.state_names,
        settings["ridge"],
        settings["frames"],
        settings["stride"],
        settings["goal_offset"],
    )

    kept, test_episodes = sorted(set(horizons)), columns["episode"][columns["test"]].unique()
    while kept:
        windows = EpisodeSubset(method.held_out_episodes(config, kept[-1] + 1, model.action_block), test_episodes)
        if len(windows):
            break
        kept.pop()
    if dropped := sorted(set(horizons) - set(kept)):
        left_out = ", ".join(map(str, dropped))
        logger.warning(f"leaving out horizons {left_out}: no test episode is long enough to roll out that many steps")
    if kept:
        found = probe_by_horizon(
            model,
            windows,
            columns,
            env.state_column,
            tuple(kept),
            settings["ridge"],
            settings["windows"],
            settings["seed"],
            device,
        )
        document["metrics"] |= {f"rollout_r2_h{h}": score for h, score in found.items() if not math.isnan(score)}
    pairs = EpisodeSubset(method.held_out_episodes(config, 2, model.action_block), test_episodes)
    if len(pairs):
        auc = surprise(model, pairs, settings["windows"], settings["seed"], device)
        if not math.isnan(auc):
            document["metrics"]["surprise_auc"] = auc
    written = {"env": settings["env"], "settings": settings, **document}
    (run_dir / FILE).write_text(json.dumps(written))
    return written
