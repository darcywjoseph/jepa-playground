"""Planning with a world model while acting: the settings of a search and the loop that repeats it."""

import inspect
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from jepa_playground.components import PREDICTORS
from jepa_playground.config import apply_override
from jepa_playground.planners import PLANNERS
from jepa_playground.planners.common import Generators
from jepa_playground.world_model import WorldModel, encode

# the LeWM evaluation's settings. Those of the planner itself are the keyword arguments of its plan function.
SETTINGS: dict[str, Any] = {
    "planner": "cem",
    "horizon": 5,
    "receding_horizon": 5,
    "action_prior": "dataset",  # dataset | range: where the search for actions starts
    "batch_tokens": 4096,  # plans imagined at once times the tokens of a frame, which bounds memory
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
    """Plans for N copies of an environment in one batch, and plans again whenever they have acted the plans out.

    It holds the plans of one batch of episodes, so a new batch needs a new one.

    Attributes:
        interval: how many environment steps a plan is followed for.
        searched: the lowest cost among the candidates of each call the planner made during the last act, one per
            copy it planned for; empty if that act needed no new plan.
    """

    def __init__(
        self,
        model: WorldModel,
        goal_frames: Any,
        action_space: Any,
        action_statistics: tuple[Tensor, Tensor] | None,
        settings: dict[str, Any],
        planner_settings: dict[str, Any],
        generator: Generators,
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
            generator: draws the candidates; one per copy keeps what is drawn for a copy apart from the others.
        """

        self.interval = settings["receding_horizon"] * model.action_block
        self.searched: list[Tensor] = []
        self._model, self._settings, self._generator, self._device = model, settings, generator, device
        self._planner_settings = planner_settings
        self._goal = encode(model, np.asarray(goal_frames)[:, None], device)[:, 0]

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
            chosen = torch.ones(len(self._goal), dtype=torch.bool) if active is None else torch.as_tensor(active)
            if chosen.any():
                self._plans = self._plans.clone()
                self._plans[chosen] = self._search(chosen, *observe())
            due = self._plans[:, : self._settings["receding_horizon"]]
            self._actions = list(due.reshape(len(due), self.interval, -1).transpose(0, 1).cpu().numpy())
        return self._actions.pop(0)

    @torch.no_grad()
    def distance(self, frames: Any) -> Tensor:
        """Returns the cost of each copy's frame, uint8 [N, H, W, 3], against its goal, [N]."""

        latents = encode(self._model, np.asarray(frames)[:, None], self._device)
        return self._model.cost(latents[:, None], self._goal)[:, 0]

    def _search(self, chosen: Tensor, frames: Any, proprio: np.ndarray | None) -> Tensor:
        """Returns new plans for the chosen copies, bool [N], searched from what is left of their current ones.

        Returns:
            [chosen.sum(), horizon, action_block * A].
        """

        latents = encode(self._model, np.asarray(frames)[chosen.numpy(), None], self._device)
        state = None if proprio is None else torch.as_tensor(proprio[chosen.numpy()], device=self._device)[:, None]
        goal = self._goal[chosen]

        def score(plans: Tensor, rows: Tensor) -> Tensor:
            own_state = None if state is None else state[rows]
            return self._model.cost(self._model.rollout(latents[rows], plans, own_state), goal[rows])

        plans_at_once = max(1, self._settings["batch_tokens"] // latents[0, 0, ..., 0].numel())

        def cost(candidates: Tensor) -> Tensor:
            plans = candidates.flatten(0, 1)[:, None]  # [B * S, 1, H, A]
            rows = torch.arange(len(goal), device=self._device).repeat_interleave(candidates.size(1))
            # batches of even size, as a GPU may round a small last one differently.
            count = math.ceil(len(plans) / plans_at_once)
            batches = zip(plans.tensor_split(count), rows.tensor_split(count), strict=True)
            # checkpointed, so that planner=grad does not hold the activations of every batch.
            costs = torch.cat([checkpoint(score, *batch, use_reentrant=False) for batch in batches])
            costs = costs.view(candidates.shape[:2])
            self.searched.append(costs.detach().min(dim=1).values)
            return costs

        start = self._first_plans[chosen]
        # random plans are drawn around the first ones each time, or they would drift.
        if self._settings["planner"] != "random":
            start = torch.cat([self._plans[chosen, self._settings["receding_horizon"] :], start], dim=1)
        horizon = self._settings["horizon"]
        generator = self._generator
        if generator is not None and not isinstance(generator, torch.Generator):
            generator = [own for own, planned in zip(generator, chosen, strict=True) if planned]
        return PLANNERS[self._settings["planner"]](
            cost,
            horizon,
            *self._limits,
            start[:, :horizon],
            generator,
            num_envs=len(start),
            **self._planner_settings,
        )
