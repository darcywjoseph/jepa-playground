"""World-model evaluation: planning success in an environment, rollout error and a probe of the state."""

import pathlib
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torchvision.utils import make_grid

from jepa_playground import envs, run
from jepa_playground.data.episodes import EpisodeDataset, split_episodes
from jepa_playground.planners import PLANNERS
from jepa_playground.world_model import WorldModel

BATCH_SIZE = 64
SHEET_COLUMNS = 10


def _frames(pixels: Any) -> Tensor:
    """uint8 frames [..., H, W, C] -> [..., C, H, W]."""

    return torch.as_tensor(np.asarray(pixels)).movedim(-1, -3)


def _windows(dataset: EpisodeDataset, count: int, seed: int, pixel_steps: int | None = None) -> dict[str, Tensor]:
    """Returns up to count windows drawn from dataset without repeats, stacked by column.

    Only the first pixel_steps steps of the pixels are kept, which saves memory on long windows; None keeps all.
    """

    if not len(dataset):
        raise ValueError("the held-out episodes hold no window this long; hold more out or ask for shorter windows.")
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:count]
    windows = []
    for index in order:
        window = dataset[int(index)]
        if pixel_steps is not None:
            # copy the kept steps, so the rest of the window's frames are freed before the next is read.
            window = {**window, "pixels": window["pixels"][:pixel_steps].clone()}
        windows.append(window)
    return {key: torch.stack([window[key] for window in windows]) for key in windows[0]}


@torch.no_grad()
def _encode(model: WorldModel, pixels: Tensor, device: torch.device) -> Tensor:
    """pixels uint8 [N, T, H, W, C] -> latents [N, T, ...], a batch at a time."""

    return torch.cat([model.encode(_frames(batch).to(device)) for batch in pixels.split(BATCH_SIZE)])


def _rounded(values: Tensor) -> Any:
    """Returns values as nested lists of floats with four significant digits, which keeps a logged line short."""

    if values.ndim > 1:
        return [_rounded(row) for row in values]
    return [float(f"{value:.4g}") for value in values.tolist()]


def plan_episodes(
    model: WorldModel,
    dataset: EpisodeDataset,
    settings: dict[str, Any],
    planner_settings: dict[str, Any],
    device: torch.device,
    run_dir: pathlib.Path | None = None,
) -> dict[str, float]:
    """Plans from dataset states to the frame goal_offset_steps later, as the LeWM evaluation does.

    Every `receding_horizon * model.action_block` environment steps, all environments are planned for in one batch.
    An episode succeeds if the environment reports success at any step within eval_budget.

    Args:
        dataset: windows of goal_offset_steps + 1 steps at frameskip 1; the first step is the start, the last the goal.
        settings: env, planner, episodes, horizon, receding_horizon, goal_offset_steps, eval_budget,
            seed and action_prior. With action_prior "dataset" the search starts at the mean and spread of the
            data's actions and is not clamped, as in the LeWM evaluation; with "range" it starts in the middle of
            the environment's action range with half its width and stays inside it.
        planner_settings: passed to the planner.
        run_dir: a run directory to log the episodes to as media, for the viewer. The goal frames go first, as one
            image of kind "plan_goal" with every episode in a grid SHEET_COLUMNS wide; its meta holds the settings.
            Then one image of kind "plan" per step, whose meta holds for each episode: "success" so far,
            "distance", the cost of its current frame against the goal, and, on a step where plans were made,
            "cost", the lowest cost among the candidates of each call the planner made.

    Returns:
        {"success_rate"}, a fraction of the episodes.
    """

    episodes, block, receding = settings["episodes"], model.action_block, settings["receding_horizon"]
    if len(dataset) < episodes:
        raise ValueError(f"the data has {len(dataset)} starting points, too few for {episodes} episodes.")
    # the starting points are drawn as the LeWM evaluation draws them.
    starts = np.sort(np.random.default_rng(settings["seed"]).choice(len(dataset), size=episodes, replace=False))
    windows = [dataset[int(index)] for index in starts]

    env = envs.make(settings["env"], episodes, settings["seed"])
    if "seed" in windows[0]:
        env.reset(seed=[int(window["seed"][0]) for window in windows])
    column = envs.ENVS[settings["env"]].state_column
    for single, window in zip(env.envs, windows, strict=True):
        single.unwrapped._set_state(window[column][0].numpy())  # type: ignore[attr-defined]
        single.unwrapped._set_goal_state(window[column][-1].numpy())  # type: ignore[attr-defined]

    pixels = torch.stack([window["pixels"] for window in windows])  # [B, T, H, W, C]
    goal = _encode(model, pixels[:, -1:], device)[:, 0]
    frames = pixels[:, :1]
    proprio = [window["proprio"][0].numpy() for window in windows] if "proprio" in windows[0] else None

    action_space = env.single_action_space
    low = torch.as_tensor(action_space.low, device=device).repeat(block)  # type: ignore[attr-defined]
    high = torch.as_tensor(action_space.high, device=device).repeat(block)  # type: ignore[attr-defined]
    prior_mean = (low + high) / 2
    if settings["action_prior"] == "dataset":
        prior_mean = dataset.action_mean.to(device).repeat(block)
        low, high = torch.full_like(low, -torch.inf), torch.full_like(high, torch.inf)
        if planner_settings.get("std", 0) is None:
            planner_settings = {**planner_settings, "std": dataset.action_std.to(device).repeat(block)}
    first_plan = prior_mean.expand(episodes, settings["horizon"], -1)
    generator = torch.Generator(device).manual_seed(settings["seed"])
    success = np.zeros(episodes, dtype=bool)
    plans = None

    def sheet(frames: Tensor) -> Tensor:
        return make_grid(_frames(frames), nrow=SHEET_COLUMNS, padding=0)

    searched: list[Tensor] = []

    def log(step: int, latents: Tensor) -> None:
        if run_dir is None:
            return
        with torch.no_grad():
            distance = model.cost(latents[:, None], goal)[:, 0]
        meta = {"success": success.tolist(), "distance": _rounded(distance)}
        if searched:
            meta["cost"] = _rounded(torch.stack(searched, dim=1))
        run.log_image(run_dir, "plan", step, sheet(frames[:, 0]), meta=meta)

    if run_dir is not None:
        meta = {**settings, "columns": SHEET_COLUMNS, "replan_every": receding * block}
        run.log_image(run_dir, "plan_goal", 0, sheet(pixels[:, -1]), meta=meta)
    for step in range(settings["eval_budget"]):
        at = step % (receding * block)
        searched.clear()
        if at == 0 or run_dir is not None:
            latents = _encode(model, frames, device)
        if at == 0:
            state = None if proprio is None else torch.as_tensor(np.stack(proprio), device=device)[:, None]

            def cost(candidates: Tensor, latents: Tensor = latents, state: Tensor | None = state) -> Tensor:
                costs = model.cost(model.rollout(latents, candidates, state), goal)
                searched.append(costs.detach().min(dim=1).values)
                return costs

            if plans is None or settings["planner"] == "random":
                start = first_plan
            else:
                start = torch.cat([plans[:, receding:], first_plan], dim=1)
            plans = PLANNERS[settings["planner"]](
                cost,
                settings["horizon"],
                low,
                high,
                start[:, : settings["horizon"]],
                generator,
                num_envs=episodes,
                **planner_settings,
            )
            actions = plans[:, :receding].reshape(episodes, receding * block, -1).cpu().numpy()
        log(step, latents)
        for index, single in enumerate(env.envs):
            # a finished environment is left alone: Gymnasium refuses to step it before a reset.
            if not success[index]:
                observation, _, success[index], _, info = single.step(actions[index, at])
                if proprio is not None:
                    # PushT reports it in the observation, TwoRoom and the toy world in the info.
                    source = observation if isinstance(observation, dict) else info
                    proprio[index] = np.asarray(source["proprio"], dtype=np.float32)
        frames = torch.as_tensor(np.stack(env.render()))[:, None]
    env.close()
    if run_dir is not None:
        searched.clear()
        log(settings["eval_budget"], _encode(model, frames, device))
    return {"success_rate": float(success.mean())}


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
    latents = _encode(model, data["pixels"], device)  # [N, H + 1, ...]
    true = latents[:, 1:]
    dimensions = [0, *range(2, true.ndim)]
    error = (_rollout(model, data, latents[:, :1], device) - true).square().mean(dim=dimensions)  # [H]
    copy = (latents[:, :1] - true).square().mean(dim=dimensions)
    metrics = {f"mse_h{h + 1}": float(value) for h, value in enumerate(error)}
    return {**metrics, **{f"copy_mse_h{h + 1}": float(value) for h, value in enumerate(copy)}}


def state_probe(
    model: WorldModel, dataset: EpisodeDataset, settings: dict[str, Any], device: torch.device
) -> dict[str, float]:
    """Fits a ridge regression from each frame's latent, averaged over its tokens, to the state.

    The probe is fitted on some of the held-out episodes and scored on the others.

    Args:
        dataset: windows with the state column of the environment; the first step of each is used.
        settings: env, windows (how many to use), test_fraction (of episodes), ridge (the penalty) and seed.

    Returns:
        {"r2"}: the variance of the state the probe explains on the test episodes, averaged over the dimensions that
        vary there; one that does not has no variance to explain.

    Raises:
        ValueError: if no dimension of the state varies on the test episodes.
    """

    column = envs.ENVS[settings["env"]].state_column
    features, states = [], []
    for part in split_episodes(dataset, settings["test_fraction"], settings["seed"]):
        data = _windows(part, settings["windows"], settings["seed"])  # type: ignore[arg-type]
        latents = _encode(model, data["pixels"], device)[:, 0]
        features.append(latents.reshape(*latents.shape[:1], -1, latents.shape[-1]).mean(dim=1).cpu().double())
        states.append(data[column][:, 0].double())

    mean, std = features[0].mean(dim=0), features[0].std(dim=0).clamp(min=1e-8)
    train, test = (torch.cat([(x - mean) / std, torch.ones(len(x), 1)], dim=1) for x in features)
    penalty = settings["ridge"] * torch.eye(train.size(1), dtype=torch.float64)
    weights = torch.linalg.solve(train.T @ train + penalty, train.T @ states[0])
    varies = (states[1] != states[1][0]).any(dim=0)
    if not varies.any():
        raise ValueError(f"the {column} column does not vary on the test episodes, so there is nothing to probe.")
    residual = (test @ weights - states[1]).square().sum(dim=0)
    total = (states[1] - states[1].mean(dim=0)).square().sum(dim=0)
    return {"r2": float((1 - residual / total)[varies].mean())}
