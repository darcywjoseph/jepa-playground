"""World-model evaluation: planning success, rollout error, a probe of the state, and what a run logs as it trains."""

import logging
import math
import pathlib
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torchvision.utils import make_grid

from jepa_playground import envs, planning, run
from jepa_playground.data.episodes import EpisodeDataset, split_episodes
from jepa_playground.eval import diagnostics, dynamics, factors
from jepa_playground.world_model import BATCH_SIZE, WorldModel, channels_first, encode

logger = logging.getLogger(__name__)

WORLD_TASKS = ("plan", "rollout", "state_probe", "analysis", "agreement")
SHEET_COLUMNS = 10
# logged while a run trains. The last is how far planning and the rollout evaluation look ahead by default.
LOGGED_HORIZONS = (1, 3, 5)


def _order(dataset: EpisodeDataset, seed: int) -> Tensor:
    """Returns the windows of dataset in the random order they are drawn in, [N]."""

    return torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))


def _windows(
    dataset: EpisodeDataset, count: int, seed: int, pixel_steps: Sequence[int] | None = None
) -> dict[str, Tensor]:
    """Returns up to count windows drawn from dataset without repeats, stacked by column.

    Only the pixels of the steps in pixel_steps are kept, which saves memory on long windows; None keeps all.
    """

    if not len(dataset):
        raise ValueError("the held-out episodes hold no window this long; hold more out or ask for shorter windows.")
    windows = []
    for index in _order(dataset, seed)[:count]:
        window = dataset[int(index)]
        if pixel_steps is not None:
            # indexing copies the kept steps, so the rest of the window's frames are freed before the next is read.
            window = {**window, "pixels": window["pixels"][list(pixel_steps)]}
        windows.append(window)
    return {key: torch.stack([window[key] for window in windows]) for key in windows[0]}


def plan_episodes(
    model: WorldModel,
    dataset: EpisodeDataset,
    settings: dict[str, Any],
    planner_settings: dict[str, Any],
    device: torch.device,
    run_dir: pathlib.Path | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Plans from dataset states to the frame goal_offset_steps later, as the LeWM evaluation does.

    Every `receding_horizon * model.action_block` environment steps, every unfinished episode is planned for again.
    An episode succeeds if the environment reports success at any step within eval_budget.

    Args:
        dataset: windows whose first step is the start and whose last, goal_offset_steps rows later, is the goal. Any
            steps between them are not used.
        settings: env, planner, episodes, horizon, receding_horizon, goal_offset_steps, eval_budget,
            seed, action_prior and batch_tokens. With action_prior "dataset" the search starts at the mean and spread of
            the data's actions and is not clamped, as in the LeWM evaluation; with "range" it starts in the middle of
            the environment's action range with half its width and stays inside it.
        planner_settings: passed to the planner.
        run_dir: a run directory to log the episodes to as media, for the viewer. The goal frames go first, as one
            image of kind "plan_goal" with every episode in a grid SHEET_COLUMNS wide; its meta holds the settings and
            "solved", whether each episode starts at its goal. Then one image of kind "plan" per step, whose meta
            holds for each episode: "success" so far, "distance", the cost of its current frame against the goal,
            and, on a step where plans were made, "cost", the lowest cost among the candidates of each call the
            planner made, which is empty for an episode that had succeeded, since no plan is made for it.

    Returns:
        metrics: {"success_rate", "solved_at_start", "success_rate_unsolved"}: the fraction of the episodes that
            succeed, the fraction whose start is at the goal already, and the fraction of the others that succeed,
            which is left out when there are no others. An episode at the goal at its start still has to be there
            after a step to succeed.
        planned: {"episode", "step", "solved_at_start", "success"} of each episode, in the order drawn. "episode" is
            its id in the dataset and "step" the row of the start within it.
    """

    episodes = settings["episodes"]
    if len(dataset) < episodes:
        raise ValueError(f"the data has {len(dataset)} starting points, too few for {episodes} episodes.")
    # the first episodes are the same however many are asked for.
    generator = np.random.default_rng(settings["seed"])
    starts = generator.permutation(len(dataset))[:episodes]
    windows = [dataset[int(index)] for index in starts]

    env = envs.make(settings["env"], episodes, settings["seed"])
    if "seed" in windows[0]:
        env.reset(seed=[int(window["seed"][0]) for window in windows])
    entry = envs.ENVS[settings["env"]]
    for single, window in zip(env.envs, windows, strict=True):
        single.unwrapped._set_state(window[entry.state_column][0].numpy())  # type: ignore[attr-defined]
        single.unwrapped._set_goal_state(window[entry.state_column][-1].numpy())  # type: ignore[attr-defined]
    solved = np.array([single.unwrapped._at_goal() for single in env.envs])  # type: ignore[attr-defined]

    pixels = torch.stack([window["pixels"] for window in windows]).numpy()  # [B, T, H, W, C]
    frames = pixels[:, 0]
    proprio = [window["proprio"][0].numpy() for window in windows] if "proprio" in windows[0] else None
    space: Any = env.single_action_space
    # the statistics repeat those of one action for every row between two steps of a window.
    width = len(space.low)
    replanner = planning.Replanner(
        model,
        pixels[:, -1],
        space,
        (dataset.action_mean[:width], dataset.action_std[:width]) if settings["action_prior"] == "dataset" else None,
        settings,
        planner_settings,
        generator.integers(2**63, size=episodes).tolist(),
        device,
    )
    success = np.zeros(episodes, dtype=bool)

    def observe() -> tuple[np.ndarray, np.ndarray | None]:
        return frames, None if proprio is None else np.stack(proprio)

    def sheet(frames: np.ndarray) -> Tensor:
        return make_grid(channels_first(frames), nrow=SHEET_COLUMNS, padding=0)

    def log(step: int, searched: list[tuple[float, ...]]) -> None:
        if run_dir is None:
            return
        meta = {"success": success.tolist(), "distance": rounded(replanner.distance(frames))}
        if searched:
            costs = iter(rounded(torch.tensor(searched)))
            meta["cost"] = [[] if done else next(costs) for done in success]
        run.log_image(run_dir, "plan", step, sheet(frames), meta=meta)

    if run_dir is not None:
        # a sheet of fewer episodes than SHEET_COLUMNS is only as wide as they are.
        columns = min(SHEET_COLUMNS, episodes)
        meta = {**settings, "columns": columns, "replan_every": replanner.interval, "solved": solved.tolist()}
        run.log_image(run_dir, "plan_goal", 0, sheet(pixels[:, -1]), meta=meta)
    for step in range(settings["eval_budget"]):
        actions = replanner.act(observe, ~success)
        log(step, replanner.searched)
        for index, single in enumerate(env.envs):
            # a finished environment is left alone: Gymnasium refuses to step it before a reset.
            if not success[index]:
                observation, _, success[index], _, info = single.step(actions[index])
                if proprio is not None:
                    # PushT reports it in the observation, TwoRoom and the toy world in the info.
                    source = observation if isinstance(observation, dict) else info
                    proprio[index] = np.asarray(source["proprio"], dtype=np.float32)
        frames = np.stack(env.render())
    env.close()
    log(settings["eval_budget"], [])
    metrics = {"success_rate": float(success.mean()), "solved_at_start": float(solved.mean())}
    if not solved.all():
        metrics["success_rate_unsolved"] = float(success[~solved].mean())
    planned = []
    for index, at_goal, reached in zip(starts, solved, success, strict=True):
        episode = dataset.episode_ids[index]
        # a window starts at every row, so the row of a start is the number of windows before it in its episode.
        step = int((dataset.episode_ids[:index] == episode).sum())
        planned.append(
            {"episode": int(episode), "step": step, "solved_at_start": bool(at_goal), "success": bool(reached)}
        )
    return metrics, planned


def wilson(successes: int, n: int) -> tuple[float, float]:
    """Returns the 95% Wilson score interval of a rate of successes out of n."""

    z, rate = 1.959964, successes / n
    centre = (rate + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    # exact at the ends, where rounding would leave a bound just off 0 or 1.
    return 0.0 if successes == 0 else centre - half, 1.0 if successes == n else centre + half


@torch.no_grad()
def _rollout(model: WorldModel, data: dict[str, Tensor], first: Tensor, device: torch.device) -> Tensor:
    """Rolls the model out from the first frame of each window along the window's actions but the last.

    Args:
        data: windows of H + 1 steps stacked by column, as `_windows` returns them.
        first: the latents of each window's first frame, [N, 1, ...].

    Returns:
        The predicted latent after each action, [N, H, ...].
    """

    predicted = []
    for index in torch.arange(len(first)).split(BATCH_SIZE):
        state = data["proprio"][index, :1].to(device) if "proprio" in data else None
        actions = data["action"][index, None, :-1].to(device)  # [n, 1, H, A]
        predicted.append(model.rollout(first[index], actions, state)[:, 0])
    return torch.cat(predicted)


def _rollout_mse(model: WorldModel, data: dict[str, Tensor], latents: Tensor, device: torch.device) -> Tensor:
    """Returns the squared error of the prediction after each of the windows' H actions, [H].

    Args:
        data: windows of H + 1 steps, as `_rollout` takes them.
        latents: the true latents of all their frames, [N, H + 1, ...].
    """

    error = _rollout(model, data, latents[:, :1], device) - latents[:, 1:]
    return error.square().mean(dim=[0, *range(2, error.ndim)])


def _copy_mse(latents: Tensor) -> Tensor:
    """Returns the squared error of predicting no change from the first of the latents [N, H + 1, ...], [H]."""

    return (latents[:, :1] - latents[:, 1:]).square().mean(dim=[0, *range(2, latents.ndim)])


@torch.no_grad()
def rollout_error(
    model: WorldModel, dataset: EpisodeDataset, settings: dict[str, Any], device: torch.device
) -> dict[str, float]:
    """Rolls the model out along held-out actions from one true frame and compares with the true latents.

    Args:
        dataset: windows of horizon + 1 steps, model.action_block rows apart.
        settings: windows (how many to use) and seed.

    Returns:
        {"mse_h<h>", "copy_mse_h<h>"} for each horizon h from 1: the error of the prediction after h actions, and of
        predicting no change from the first frame.
    """

    data = _windows(dataset, settings["windows"], settings["seed"])
    latents = encode(model, data["pixels"], device)  # [N, H + 1, ...]
    error = _rollout_mse(model, data, latents, device)
    metrics = {f"mse_h{h + 1}": float(value) for h, value in enumerate(error)}
    return {**metrics, **{f"copy_mse_h{h + 1}": float(value) for h, value in enumerate(_copy_mse(latents))}}


def _other_actions(dataset: EpisodeDataset, count: int, seed: int) -> Tensor:
    """Returns the actions of another episode for each window `_windows` draws: those of the next in the same order."""

    order = _order(dataset, seed)
    episodes = dataset.episode_ids[order]
    others = [
        order[(position + int((episodes.roll(-position) != episodes[position]).nonzero()[0])) % len(order)]
        for position in range(min(count, len(order)))
    ]
    return torch.stack([dataset[int(index)]["action"] for index in others])


def logged_windows(episodes: Callable[[int], EpisodeDataset], num_steps: int, count: int) -> dict[str, Tensor] | None:
    """Returns the windows a run measures `action_metrics` on, or None, with a warning, if there are none.

    "other_action" holds the actions of a window of another episode for each, since those of the same episode are often
    alike. It is left out, with a warning, if all the windows are of one episode.

    Args:
        episodes: episodes(T) returns the windows of T steps to draw from, model.action_block rows apart.
        num_steps: how many steps the method trains on. The windows have more if the last of LOGGED_HORIZONS needs
            them and the episodes are long enough.
        count: how many windows to use, or all of them if there are fewer.
    """

    wanted = max(num_steps, LOGGED_HORIZONS[-1] + 1)
    for fewest_episodes in (2, 1):
        for steps in range(wanted, num_steps - 1, -1):
            dataset = episodes(steps)
            if len(dataset.episode_ids.unique()) < fewest_episodes:
                continue
            if steps < wanted:
                logger.warning(f"The episodes are short, so no rollout error is logged beyond {steps - 1} actions.")
            data = _windows(dataset, count, seed=0)
            if fewest_episodes == 2:
                return {**data, "other_action": _other_actions(dataset, count, seed=0)}
            logger.warning(
                "The held-out windows are all of one episode, whose actions are too alike to tell whether the "
                "predictor reads them, so shuffled_action_loss is not logged."
            )
            return data
    logger.warning(f"No window of {num_steps} steps is held out, so the action signals are not logged.")
    return None


@torch.no_grad()
def action_metrics(
    model: Any,
    data: dict[str, Tensor],
    num_steps: int,
    device: torch.device,
    latents: Tensor | None = None,
    full: bool = False,
) -> dict[str, float]:
    """Measures in eval mode whether the model's predictions depend on the actions and how fast rollouts drift.

    Args:
        model: a world model whose `latent_loss(latents, actions, states)` is the prediction loss it trains with.
        data: windows from `logged_windows`. Use the same ones at every step, so that only the model moves the numbers.
        num_steps: how many steps the method trains on.
        latents: those of the windows' frames, from an encoder that does not train; None encodes them.
        full: also measure every other rollout length the windows hold, and "rollout_copy_mse_h<h>".

    Returns:
        "true_action_loss": the prediction loss on the windows.
        "shuffled_action_loss": the same with every window given its "other_action", and its own frames and states. A
            predictor that ignores the actions scores the same on both. Missing if the windows have no such column.
        "rollout_mse_h<h>": what `rollout_error` calls mse_h<h>, for each h of LOGGED_HORIZONS the windows hold.
        "rollout_copy_mse_h<h>": what `rollout_error` calls copy_mse_h<h>, for the same windows.
    """

    with diagnostics.eval_mode(model):
        if latents is None:
            latents = encode(model, data["pixels"], device)
        states = data["proprio"][:, :num_steps].to(device) if "proprio" in data else None
        metrics = {
            name: model.latent_loss(latents[:, :num_steps], data[key][:, : num_steps - 1].to(device), states).item()
            for name, key in (("true_action_loss", "action"), ("shuffled_action_loss", "other_action"))
            if key in data
        }
        steps = latents.size(1) if full else LOGGED_HORIZONS[-1] + 1
        rolled = {key: column[:, :steps] for key, column in data.items()}
        errors = _rollout_mse(model, rolled, latents[:, :steps], device).tolist()
        for h, error in enumerate(errors, 1):
            if full or h in LOGGED_HORIZONS:
                metrics[f"rollout_mse_h{h}"] = error
        if full:
            metrics |= {f"rollout_copy_mse_h{h}": copy for h, copy in enumerate(_copy_mse(latents).tolist(), 1)}
        return metrics


def state_probe(
    model: WorldModel, dataset: EpisodeDataset, settings: dict[str, Any], device: torch.device
) -> dict[str, float]:
    """Fits a ridge regression from each frame's latent, averaged over its tokens, to the state.

    An angle is fitted as its sine and cosine and scored as one dimension, since its number jumps at a whole turn. The
    probe is fitted on some of the held-out episodes and scored on the others.

    Args:
        dataset: windows with the state column of the environment; the first step of each is used.
        settings: env, windows (how many to use), test_fraction (of episodes), ridge (the penalty) and seed.

    Returns:
        {"r2"}: the variance of the state the probe explains on the test episodes, averaged over the dimensions that
        vary there; one that does not has no variance to explain.

    Raises:
        ValueError: if no dimension of the state varies on the test episodes.
    """

    env = envs.ENVS[settings["env"]]
    column = env.state_column
    features, states = [], []
    for part in split_episodes(dataset, settings["test_fraction"], settings["seed"]):
        data = _windows(part, settings["windows"], settings["seed"])  # type: ignore[arg-type]
        latents = encode(model, data["pixels"], device)[:, 0]
        features.append(latents.reshape(*latents.shape[:1], -1, latents.shape[-1]).mean(dim=1).cpu())
        states.append(data[column][:, 0])

    fit = torch.arange(len(features[0]) + len(features[1])) < len(features[0])
    truth = factors.state_coordinates(torch.cat(states), env.state_names, env.angles)
    predicted = dynamics.fit_probe(torch.cat(features), truth, fit, settings["ridge"])
    scores = dynamics.r_squared(predicted[~fit], truth[~fit])
    if scores.isnan().all():
        raise ValueError(f"the {column} column does not vary on the test episodes, so there is nothing to probe.")
    return {"r2": float(scores.nanmean())}


def rounded(values: torch.Tensor) -> Any:
    """Returns values as nested lists of floats with four significant digits, which keeps a logged line short."""

    if values.ndim > 1:
        return [rounded(row) for row in values]
    return [float(f"{value:.4g}") for value in values.tolist()]
