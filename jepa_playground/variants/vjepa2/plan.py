"""Plan with V-JEPA 2-AC.

Usage:
    python -m jepa_playground.variants.vjepa2.plan <config.yaml> planning.episodes=5 planning.samples=200

Pick actions whose predicted future looks most like the goal state.

Energy = L1 distance between the predicted embedding after the planned actions and the goal image's embedding.
The Cross-Entropy Method (CEM), searches for low-energy actions:
    1. sample many action sequences from the gaussian
    2. roll each through the world model, score the final prediction against the goal
    3. keep the best few, move mean and std toward the best few and repeat.

model-predictive control - execute only the first planned action, observe the new frame, plan again.

Note the world model never sees pixels of the future, the goal is only an image.
"""

import argparse
from typing import Any

import torch
from torch.nn import functional as F

from jepa_playground import encoder, run
from jepa_playground.config import load_config
from jepa_playground.utils import training_utils
from jepa_playground.variants.vjepa2 import toy_env
from jepa_playground.variants.vjepa2.ac_predictor import ACPredictor
from jepa_playground.variants.vjepa2.train_ac import encode_frames, load_frozen_encoder


@torch.no_grad()
def cem(
    predictor: ACPredictor,
    z: torch.Tensor,
    state: torch.Tensor,
    goal: torch.Tensor,
    horizon: int,
    samples: int,
    topk: int,
    iterations: int,
    momentum_mean: float,
    momentum_std: float,
) -> torch.Tensor:
    """
    Cross-Entropy Method (CEM) for planning.

        Args:
        z: embedding of the current frame [1, 1, N, D].
        state: current state [1, 1, 2].
        goal: embedding of the goal frame [1, 1, N, D].
        horizon: actions per sequence.
        samples, topk, iterations: CEM sizes.
        momentum_mean, momentum_std: how much of the old mean / std to keep each iteration.

    Returns:
        The planned action sequence [horizon, 2] (the final mean).

    Raises:
        ValueError: if topk is below 2, since the std of a single plan is undefined.
    """

    if topk < 2:
        raise ValueError(f"planning.topk is {topk}. It must be at least 2 so the best plans have a spread.")

    mean = torch.zeros(horizon, 2, device=z.device)
    std = torch.full((horizon, 2), toy_env.MAX_STEP, device=z.device)

    for _ in range(iterations):
        plans = (mean + std * torch.randn(samples, horizon, 2, device=z.device)).clamp(
            -toy_env.MAX_STEP, toy_env.MAX_STEP
        )  # [S, H, 2]

        # imagined rollout.
        frames, states = z.expand(samples, -1, -1, -1), state.expand(samples, -1, -1)
        for h in range(horizon):
            prediction = predictor(frames, plans[:, : h + 1], states)[:, -1:]  # [S, 1, N, D]
            frames = torch.cat([frames, F.layer_norm(prediction, (prediction.size(-1),))], dim=1)
            states = torch.cat([states, toy_env.step(states[:, -1:], plans[:, h : h + 1])], dim=1)

        energy = (frames[:, -1] - goal[:, 0]).abs().sum(dim=-1).mean(dim=-1)  # [S]
        best = plans[energy.topk(topk, largest=False).indices]  # [topk, H, 2]
        mean = momentum_mean * mean + (1 - momentum_mean) * best.mean(dim=0)
        std = momentum_std * std + (1 - momentum_std) * best.std(dim=0)

    return mean


def run_episode(
    vit: encoder.VisionTransformer,
    predictor: ACPredictor,
    generator: torch.Generator,
    plan_config: dict[str, Any],
    device: torch.device,
) -> tuple[float, float]:
    """Run a single episode of planning.

    Args:
        vit: frozen V-JEPA 2 encoder.
        predictor: trained action-conditioned predictor.
        generator: random number generator for reproducibility.
        plan_config: planning hyperparameters.
        device: device to run on.

    Returns:
        (start distance, final distance) between the disc and the goal.

    """

    background = toy_env.random_background(generator)
    state, goal_state = (toy_env.MARGIN + torch.rand(2, 2, generator=generator) * (1 - 2 * toy_env.MARGIN)).unbind(0)
    goal = encode_frames(vit, toy_env.render(goal_state, background)[None, None].to(device))
    start = (state - goal_state).norm().item()

    for _ in range(plan_config["max_steps"]):
        z = encode_frames(vit, toy_env.render(state, background)[None, None].to(device))
        plan = cem(
            predictor,
            z,
            state[None, None].to(device),
            goal,
            plan_config["horizon"],
            plan_config["samples"],
            plan_config["topk"],
            plan_config["iterations"],
            plan_config["momentum_mean"],
            plan_config["momentum_std"],
        )
        state = toy_env.step(state, plan[0].cpu())  # execute the first action only, then re-plan

    return start, (state - goal_state).norm().item()


def main() -> None:
    """Plan from random starts to random goals and report how close the disc gets."""

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "config", help="the V-JEPA 2-AC config, e.g. jepa_playground/variants/vjepa2/configs/toy_VJEPA2_AC.yaml"
    )
    parser.add_argument(
        "overrides", nargs="*", help="config values to replace, as section.key=value, e.g. planning.samples=200"
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config, args.overrides)
    except ValueError as error:
        parser.error(str(error))

    plan_config = config["planning"]

    device = training_utils.pick_device(config["runtime"]["device"])
    checkpoint = torch.load(run.run_dir(config) / "ckpt.pt", map_location="cpu")
    vit = load_frozen_encoder(None, config["model"])
    vit.load_state_dict(checkpoint["encoder"])  # the exact encoder the predictor was trained with
    vit.to(device)
    predictor = ACPredictor(
        vit.grid_size,
        embedding_dimension=config["model"]["embedding_dimension"],
        predictor_dimension=config["model"]["predictor_dimension"],
        depth=config["model"]["predictor_depth"],
        num_heads=config["model"]["num_heads"],
    )
    predictor.load_state_dict(checkpoint["predictor"])
    predictor.to(device).eval()

    generator = torch.Generator().manual_seed(plan_config["seed"])
    results = [run_episode(vit, predictor, generator, plan_config, device) for _ in range(plan_config["episodes"])]
    for i, (start, end) in enumerate(results):
        print(f"episode {i}: distance to goal {start:.3f} -> {end:.3f}")

    starts, ends = torch.tensor(results).unbind(1)
    print(
        f"mean distance {starts.mean():.3f} -> {ends.mean():.3f}; "
        f"reached (< {plan_config['success_radius']}): {(ends < plan_config['success_radius']).float().mean():.0%}"
    )


if __name__ == "__main__":
    main()
