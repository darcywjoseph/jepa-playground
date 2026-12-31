"""State probes, matched factors, dynamics, geometry, surprise and PCA of a world model, written to analysis.json."""

import json
import logging
import math
import pathlib
from typing import Any

import torch
from torch import Tensor

from jepa_playground import envs, run, variants
from jepa_playground.data.episodes import EpisodeDataset, EpisodeSubset
from jepa_playground.eval import diagnostics, dynamics, factors, geometry, latents, world
from jepa_playground.eval.dynamics import fit_probe, r_squared
from jepa_playground.world_model import BATCH_SIZE, WorldModel, encode

logger = logging.getLogger(__name__)

SETTINGS: dict[str, Any] = {
    "env": None,
    "ridge": 1.0,
    "frames": 2000,
    "stride": None,
    "goal_offset": 25,
    "horizons": (1, 8, 16),
    "windows": 500,
    **latents.SETTINGS,
}
COMPONENTS = 3
WRONG_ACTIONS = 8
FILE = "analysis.json"


def analyse(
    columns: dict[str, Tensor],
    column: str,
    names: tuple[str, ...],
    ridge: float,
    frames: int,
    stride: int,
    goal_offset: int,
    factor_names: tuple[str, ...] = (),
    angles: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Fits on train frames and scores on test frames, but effective rank, neighbourhoods and PCA read both.

    `geometry.neighbourhoods` reads the train frames too, as it fits nothing and more frames give a finer score.

    Args:
        columns: output of `latents.run_latents`.
        column: the state column.
        names: one per state entry. Falls back to "<column>_<i>" if the count is wrong.
        frames: max test frames to return, taken at a fixed stride so episodes stay in order.
        stride: rows per model step, for the dynamics metrics.
        goal_offset: how many rows before a goal `dynamics.distance_alignment` looks.
        factor_names: the state entries that `factors.match` and `geometry.neighbourhoods` read. One that does not
            vary on the train or on the test frames is left out with a warning.
        angles: those of names that are angles in radians. The probe fits the sine and cosine of one and scores
            them together, since its number jumps at a whole turn.

    Returns:
        "column", "names", "r2" (per name, None if constant), "metrics" ("r2" mean, "r2_<name>", "matched_pearson"
        mean, "effective_rank", "top3_variance", "distance_alignment", "linear_dynamics_r2", "inverse_dynamics_r2",
        "straightness", "smoothness", "gaussian_distance", "isotropy", "trustworthiness", "continuity"; a metric of
        `factors`, `dynamics` or `geometry` is left out where it cannot be computed, the action ones without an
        "action" column), "matched" (per factor, the "latent" matched to it, counted from 0, and their "pearson"),
        "variance" (ratio per component) and "frames" ("episode", "step", "state", "predicted", "components" per
        returned frame, a predicted angle in the turn nearest to the true one).

    Raises:
        ValueError: if every state entry is constant on the test frames.
    """

    features, test, state = columns["latents"], columns["test"], columns[column].float()
    if len(names) != state.size(1):
        names = tuple(f"{column}_{index}" for index in range(state.size(1)))
        factor_names = ()
    coordinates = factors.state_coordinates(state, names, angles)
    predicted = fit_probe(features, coordinates, ~test, ridge)
    scores = {
        name: None if score.isnan() else float(score)
        for name, score in zip(names, r_squared(predicted[test], coordinates[test]), strict=True)
    }
    varying = [score for score in scores.values() if score is not None]
    if not varying:
        raise ValueError(f"the {column} column is constant on the test frames.")
    components, shares = diagnostics.principal_components(features, COMPONENTS)

    rows = test.nonzero().flatten()
    rows = rows[:: max(1, math.ceil(len(rows) / frames))]
    shown = predicted[rows, :, 0]
    for index, name in enumerate(names):
        if name in angles:
            true = state[rows, index]
            error = torch.atan2(*predicted[rows, index].T) - true
            shown[:, index] = true + (error + math.pi) % math.tau - math.pi
    metrics = {
        "r2": sum(varying) / len(varying),
        **{f"r2_{name}": score for name, score in scores.items() if score is not None},
        "effective_rank": diagnostics.effective_rank(features),
        "top3_variance": float(shares[:3].sum()),
    }
    varies = (state[test] != state[test][0]).any(dim=0) & (state[~test] != state[~test][0]).any(dim=0)
    kept = [name for name in factor_names if varies[names.index(name)]]
    if constant := [name for name in factor_names if name not in kept]:
        logger.warning(f"leaving out factors {', '.join(constant)}: constant on the train frames or the test frames")
    truth, wraps = state[:, [names.index(name) for name in kept]], [name in angles for name in kept]
    pairs = factors.match(features, truth, wraps, test)
    if pairs:
        metrics["matched_pearson"] = sum(pearson for _, pearson in pairs) / len(pairs)
    episode, action = columns["episode"], columns.get("action")
    found = {"distance_alignment": dynamics.distance_alignment(features, state, episode, test, goal_offset)}
    if action is not None:
        found["linear_dynamics_r2"] = dynamics.linear_dynamics(features, action, episode, test, stride, ridge)
        found["inverse_dynamics_r2"] = dynamics.inverse_dynamics(features, action, episode, test, stride, ridge)
    found["straightness"] = dynamics.straightness(features, episode, test, stride)
    found["smoothness"] = dynamics.smoothness(features, episode, test, stride)
    found["gaussian_distance"] = geometry.gaussian_distance(features[test])
    found["isotropy"] = geometry.isotropy(features[test])
    if kept:
        found["trustworthiness"], found["continuity"] = geometry.neighbourhoods(features, truth, wraps, episode)
    metrics |= {key: value for key, value in found.items() if not math.isnan(value)}
    return {
        "column": column,
        "names": list(names),
        "r2": scores,
        "metrics": metrics,
        "matched": {name: {"latent": pair[0], "pearson": pair[1]} for name, pair in zip(kept, pairs, strict=False)},
        "variance": world.rounded(shares),
        "frames": {
            "episode": columns["episode"][rows].tolist(),
            "step": columns["step"][rows].tolist(),
            "state": world.rounded(state[rows]),
            "predicted": world.rounded(shown),
            "components": world.rounded(components[rows]),
        },
    }


@torch.no_grad()
def probe_by_horizon(
    model: WorldModel,
    windows: EpisodeDataset,
    columns: dict[str, Tensor],
    column: str,
    names: tuple[str, ...],
    angles: tuple[str, ...],
    horizons: tuple[int, ...],
    ridge: float,
    count: int,
    seed: int,
    device: torch.device,
) -> dict[int, tuple[float, float]]:
    """Fits the state probe on the train frames' latents and scores it on latents the model rolled out.

    Args:
        windows: windows of max(horizons) + 1 steps, model.action_block rows apart, from test episodes.
        columns: output of `latents.run_latents`; the probe is fitted on its rows not marked "test".
        column: the state column.
        names: one per state entry.
        angles: those of names that are angles in radians, fitted and scored as in `analyse`.
        horizons: how many actions to roll out from a window's first frame before reading the state.
        count: max windows to draw, by seed.

    Returns:
        Per horizon, the R² of the state after that many actions, averaged over the state entries, and how far that
        is below the R² the probe gets from the true latents of the same frames. The first moves with the frames
        drawn; the drop is what the rollout lost. The error is set against the spread of each entry over all test
        frames, as for the probe of true frames, and not over the windows drawn, where it can be far smaller. Empty
        if no entry varies on the test frames. Every horizon is scored on the same windows, so a warning is logged
        if under half of the test episodes are long enough to hold one.
    """

    test = columns["test"]
    long_enough, held_out = len(windows.episode_ids.unique()), len(columns["episode"][test].unique())
    if 2 * long_enough < held_out:
        logger.warning(
            f"the horizons are scored on windows from {long_enough} of {held_out} test episodes, the ones long "
            f"enough to roll out {max(horizons)} steps; give shorter horizons= to score more of them"
        )

    data = world._windows(windows, count, seed, pixel_steps=(0, *horizons))
    # the first frame, then the true frame at each horizon, [N, 1 + len(horizons), ...].
    seen = encode(model, data["pixels"], device)
    predicted = world._rollout(model, data, seen[:, :1], device)  # [N, H, ...]
    # each window's rolled-out latents by horizon, then its true ones.
    scored = torch.cat([predicted[:, [h - 1 for h in horizons]], seen[:, 1:]], dim=1).flatten(0, 1)
    scored = scored.reshape(len(scored), -1, scored.size(-1)).mean(dim=1).float().cpu()
    state = factors.state_coordinates(columns[column].float(), names, angles)  # [F, K, 2]
    train = state[~test]
    features = torch.cat([columns["latents"][~test], scored])
    targets = torch.cat([train, train.new_zeros(len(scored), *train.shape[1:])])
    read = fit_probe(features, targets, torch.arange(len(features)) < len(train), ridge)[len(train) :]
    read = read.unflatten(0, (-1, 2 * len(horizons))).double()  # [N, 2 * len(horizons), K, 2]
    spread = state[test].double().var(dim=0, correction=0).sum(dim=1)  # [K]
    if not (spread > 0).any():
        return {}

    def r2(index: int, horizon: int) -> float:
        true = factors.state_coordinates(data[column][:, horizon], names, angles)
        error = (read[:, index] - true).square().sum(dim=2).mean(dim=0)
        return float((1 - error / spread)[spread > 0].mean())

    scores = {}
    for index, horizon in enumerate(horizons):
        rolled = r2(index, horizon)
        scores[horizon] = (rolled, r2(len(horizons) + index, horizon) - rolled)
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
    latents = encode(model, data["pixels"], device)  # [N, 2, ...]
    # shift each window by 1 to N - 1 places, so it never draws its own action.
    shift = torch.randint(1, total, (total, wrong), generator=torch.Generator().manual_seed(seed))
    drawn = torch.cat([torch.arange(total)[:, None], (torch.arange(total)[:, None] + shift) % total], dim=1)
    scores = []
    for index in torch.arange(total).split(max(1, BATCH_SIZE // (1 + wrong))):
        state = data["proprio"][index, :1].to(device) if "proprio" in data else None
        actions = data["action"][drawn[index], :1].to(device)  # [n, 1 + wrong, 1, A], the true action first
        cost = model.cost(model.rollout(latents[index, :1], actions, state), latents[index, 1])  # [n, 1 + wrong]
        true, fake = cost[:, :1], cost[:, 1:]
        scores.append((fake > true).float().mean(dim=1) + (fake == true).float().mean(dim=1) / 2)
    return float(torch.cat(scores).mean())


def run_analysis(
    run_dir: pathlib.Path,
    settings: dict[str, Any],
    device: torch.device,
    trained: tuple[dict[str, Any], dict[str, Any]],
    name: str = "ckpt.pt",
) -> dict[str, Any]:
    """Runs `analyse`, `probe_by_horizon` and `surprise` on a run's cached latents and writes FILE beside them.

    Args:
        settings: overrides SETTINGS. env picks the state column and names; episodes, test_fraction and seed go
            to `latents.run_latents`; stride None is the world model's action_block, and the file holds the number.
            horizons and windows go to `probe_by_horizon`, on the test episodes; a horizon longer than every one
            of them is left out with a warning. windows and seed also go to `surprise`, on the test episodes.
        device: for encoding, if the latents are not cached, and for the world model.
        trained: the run's config and checkpoint, from `run.load_trained`.
        name: the checkpoint in run_dir that trained holds.

    Returns:
        What FILE holds: "env", "settings" as resolved, and the output of `analyse`, whose metrics gain
        "rollout_r2_h<h>" and "rollout_r2_drop_h<h>" per horizon kept and "surprise_auc" if the test episodes give 2
        or more windows of 2 steps.

    Raises:
        ValueError: for a run that is not a world model, data without the state column, a stride
            or goal_offset below 1, or a horizon below 1.
    """

    settings = {**SETTINGS, **settings}
    env = envs.ENVS[settings["env"]]
    config, checkpoint = trained
    columns = latents.run_latents(run_dir, {key: settings[key] for key in latents.SETTINGS}, device, trained, name)
    if env.state_column not in columns:
        raise ValueError(f"the run's data has no {env.state_column} column, which {settings['env']} needs.")
    horizons = settings["horizons"]
    settings["horizons"] = horizons = (horizons,) if isinstance(horizons, int) else tuple(horizons)
    if not all(isinstance(horizon, int) and horizon >= 1 for horizon in horizons):
        raise ValueError(f"horizons is {horizons!r}; give whole numbers of model steps from 1, such as horizons=1,16.")
    method = variants.method(config)
    assert method.load_world_model is not None and method.held_out_episodes is not None
    model = method.load_world_model(config, checkpoint, device)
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
        env.factors,
        env.angles,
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
            env.state_names,
            env.angles,
            tuple(kept),
            settings["ridge"],
            settings["windows"],
            settings["seed"],
            device,
        )
        for horizon, (score, drop) in found.items():
            if not math.isnan(score):
                document["metrics"] |= {f"rollout_r2_h{horizon}": score, f"rollout_r2_drop_h{horizon}": drop}
    pairs = EpisodeSubset(method.held_out_episodes(config, 2, model.action_block), test_episodes)
    if len(pairs):
        auc = surprise(model, pairs, settings["windows"], settings["seed"], device)
        if not math.isnan(auc):
            document["metrics"]["surprise_auc"] = auc
    written = {"env": settings["env"], "settings": settings, **document}
    run.write_text(run.evaluation_dir(run_dir, name) / FILE, json.dumps(written))
    return written
