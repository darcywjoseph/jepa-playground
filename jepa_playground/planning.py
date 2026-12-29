"""Planning with a world model while acting: the settings of a search and the loop that repeats it."""

import inspect
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor

from jepa_playground.components import PREDICTORS
from jepa_playground.config import apply_override
from jepa_playground.planners import PLANNERS
from jepa_playground.world_model import WorldModel, encode

# the LeWM evaluation's settings. Those of the planner itself are the keyword arguments of its plan function.
SETTINGS: dict[str, Any] = {
    "planner": "cem",
    "horizon": 5,
    "receding_horizon": 5,
    "action_prior": "dataset",  # dataset | range: where the search for actions starts
    "batch_tokens": 2048,  # candidates imagined at once times the tokens of a frame, which bounds memory
}


def read_settings(defaults: dict[str, Any], overrides: Sequence[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Applies key=value overrides to defaults and to the settings of the planner they choose.

    Args:
        defaults: SETTINGS, and any settings of the caller's own.

    Returns:
        (defaults, the planner's settings), each with its overrides applied.

    Raises:
        ValueError: if an override names no setting of either, or its value does not fit.
    """

    chosen = (text.removeprefix("planner=") for text in overrides if text.startswith("planner="))
    name = next(chosen, defaults["planner"])
    if name not in PLANNERS:
        raise ValueError(f"planner is {name!r}; choose from {', '.join(PLANNERS)}.")
    parameters = inspect.signature(PLANNERS[name]).parameters.values()
    own = {p.name: p.default for p in parameters if p.kind is p.KEYWORD_ONLY and p.name != "num_envs"}
    merged = {**defaults, **own}
    for override in overrides:
        apply_override(merged, override)
    if merged["action_prior"] not in ("dataset", "range"):
        raise ValueError(f"action_prior is {merged['action_prior']!r}; use dataset or range.")
    if not 1 <= merged["receding_horizon"] <= merged["horizon"]:
        raise ValueError(f"receding_horizon is {merged['receding_horizon']}; use 1 to horizon, {merged['horizon']}.")
    return {key: merged[key] for key in defaults}, {key: merged[key] for key in own}


def check_predictor(config: dict[str, Any]) -> None:
    """Raises ValueError if the predictor of config's run reads no actions, so there is no choosing between plans."""

    name = config.get("model", {}).get("predictor")
    if name in PREDICTORS and PREDICTORS[name].requires is None:
        raise ValueError(
            f"model.predictor is {name!r}, which reads no actions, so every plan costs the same and planning cannot "
            "choose one. Plan with a run that has a predictor."
        )


class Replanner:
    """Plans for N copies of an environment, and plans again whenever they have acted the plans out.

    It searches for a group of copies at a time, sized by batch_tokens, and each copy has its own random numbers. It
    holds the plans of one batch of episodes, so a new batch needs a new one.

    Attributes:
        interval: how many environment steps a plan is followed for.
        searched: for each copy the last act planned for, the lowest cost among its candidates in each call the planner
            made; empty if that act needed no new plan.
    """

    def __init__(
        self,
        model: WorldModel,
        goal_frames: Any,
        action_space: Any,
        action_statistics: tuple[Tensor, Tensor] | None,
        settings: dict[str, Any],
        planner_settings: dict[str, Any],
        seeds: Sequence[int],
        device: torch.device,
    ) -> None:
        """
        Args:
            goal_frames: what each copy should look like in the end, uint8 [N, H, W, 3].
            action_space: the Box of one copy's actions.
            action_statistics: the mean and spread, [A] each, of the actions in the model's data. The search starts
                there and is not clamped. None starts it in the middle of the action space with half its width and
                keeps it inside.
            settings: planner, horizon and receding_horizon, both in actions of the model, and batch_tokens.
            planner_settings: passed to the planner.
            seeds: one per copy, for the random numbers of its searches.
        """

        self.interval = settings["receding_horizon"] * model.action_block
        self.searched: list[tuple[float, ...]] = []
        self._model, self._settings, self._device = model, settings, device
        self._generators = [torch.Generator(device).manual_seed(seed) for seed in seeds]
        self._planner_settings = planner_settings
        self._goal = encode(model, np.asarray(goal_frames)[:, None], device)[:, 0]
        # the random planner has no samples, and samples=0 fails in the planner, as it did before groups.
        tokens = planner_settings.get("samples", 1) * self._goal[0, ..., 0].numel()
        self._group_size = max(1, settings["batch_tokens"] // max(1, tokens))

        low = torch.as_tensor(action_space.low, device=device).repeat(model.action_block)
        high = torch.as_tensor(action_space.high, device=device).repeat(model.action_block)
        middle = (low + high) / 2
        if action_statistics is not None:
            middle, spread = (values.to(device).repeat(model.action_block) for values in action_statistics)
            low, high = torch.full_like(low, -torch.inf), torch.full_like(high, torch.inf)
            if planner_settings.get("std", 0) is None:
                self._planner_settings = {**planner_settings, "std": spread}
        self._limits = low, high
        self._first_plans = middle.expand(len(self._goal), settings["horizon"], -1)
        self._plans = self._first_plans
        self._actions: list[np.ndarray] = []  # what is left to do of the current plans, [N, A] each

    def act(self, observe: Callable[[], tuple[Any, np.ndarray | None]], active: np.ndarray | None = None) -> np.ndarray:
        """Returns the next action of each copy, float32 [N, A].

        Args:
            observe: returns the current frames, uint8 [N, H, W, 3], and the proprioception, [N, P], or None for a
                model that needs none. It is called only when new plans are due.
            active: the copies to plan for, bool [N]; every copy when omitted. The others keep the plan they had,
                so their actions mean nothing.
        """

        self.searched = []
        if not self._actions:
            chosen = torch.arange(len(self._goal)) if active is None else torch.as_tensor(active).nonzero()[:, 0]
            if len(chosen):
                self._plans = self._plans.clone()
                frames, proprio = observe()
                latents = encode(self._model, np.asarray(frames)[:, None], self._device)
                state = None if proprio is None else torch.as_tensor(proprio, device=self._device)[:, None]
                for group in chosen.split(self._group_size):
                    self._plans[group] = self._search(group, latents[group], None if state is None else state[group])
            due = self._plans[:, : self._settings["receding_horizon"]]
            self._actions = list(due.reshape(len(due), self.interval, -1).transpose(0, 1).cpu().numpy())
        return self._actions.pop(0)

    @torch.no_grad()
    def distance(self, frames: Any) -> Tensor:
        """Returns the cost of each copy's frame, uint8 [N, H, W, 3], against its goal, [N]."""

        latents = encode(self._model, np.asarray(frames)[:, None], self._device)
        return self._model.cost(latents[:, None], self._goal)[:, 0]

    def _search(self, group: Tensor, latents: Tensor, state: Tensor | None) -> Tensor:
        """Returns new plans for a group of copies, searched from what is left of their current ones.

        Args:
            group: which copies, [G].
            latents: those of their current frames, [G, 1, ...].
            state: their proprioception, [G, 1, P], or None.

        Returns:
            [G, horizon, action_block * A].
        """

        goal = self._goal[group]
        lowest: list[Tensor] = []

        def cost(candidates: Tensor) -> Tensor:
            costs = self._model.cost(self._model.rollout(latents, candidates, state), goal)
            lowest.append(costs.detach().min(dim=1).values)
            return costs

        start = self._first_plans[group]
        # random plans are drawn around the first ones each time, or they would drift.
        if self._settings["planner"] != "random":
            start = torch.cat([self._plans[group, self._settings["receding_horizon"] :], start], dim=1)
        horizon = self._settings["horizon"]
        plans = PLANNERS[self._settings["planner"]](
            cost,
            horizon,
            *self._limits,
            start[:, :horizon],
            [self._generators[row] for row in group],
            num_envs=len(group),
            **self._planner_settings,
        )
        self.searched += zip(*(costs.tolist() for costs in lowest), strict=True)
        return plans
