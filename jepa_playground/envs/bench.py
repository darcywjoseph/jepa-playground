"""Time how fast an environment steps, with and without rendering.

Usage: jepa-playground bench-env <name> [--copies 1 16 256] [--seconds 2] [--out file.json]
"""

import argparse
import contextlib
import pathlib
import time
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch

from jepa_playground import envs, run

if TYPE_CHECKING:
    from gymnasium.vector import SyncVectorEnv

SEED = 0
WARMUP_STEPS = 5  # the first render sets up its drawing surface
ACTION_BATCHES = 64  # random actions made before timing and used in turn


class Timing(NamedTuple):
    """How fast a number of copies of one environment step together."""

    copies: int
    steps_per_second: float  # stepping alone
    render_steps_per_second: float  # each step followed by a render of every copy
    steps: int  # vector steps timed without rendering
    render_steps: int  # vector steps timed with rendering


def time_steps(env: "SyncVectorEnv", actions: np.ndarray, render: bool, seconds: float) -> tuple[float, int]:
    """Steps env from a seeded reset until the timed steps have taken seconds.

    Gymnasium refuses to step a finished copy, so each is reset before the next step, outside the timed region.

    Args:
        actions: [T, copies, ...], one batch of actions per step, used in turn and then again from the first.
        render: whether a timed step includes a render of every copy.

    Returns:
        (environment steps per second, counting every copy; vector steps timed).
    """

    def timed_step(index: int) -> float:
        start = time.perf_counter()
        _, _, terminated, truncated, _ = env.step(actions[index % len(actions)])
        if render:
            env.render()
        elapsed = time.perf_counter() - start

        finished = terminated | truncated
        if finished.any():
            env.reset(seed=SEED, options={"reset_mask": finished})
        return elapsed

    env.reset(seed=SEED)
    for index in range(WARMUP_STEPS):
        timed_step(index)

    spent, steps = 0.0, 0
    while spent < seconds:
        spent += timed_step(WARMUP_STEPS + steps)
        steps += 1
    return env.num_envs * steps / spent, steps


def time_copies(name: str, copies: int, seconds: float) -> Timing:
    """Times the named environment in both modes, each for seconds."""

    with contextlib.closing(envs.make(name, copies, SEED)) as env:
        actions = np.stack([env.action_space.sample() for _ in range(ACTION_BATCHES)])
        rate, steps = time_steps(env, actions, render=False, seconds=seconds)
        render_rate, render_steps = time_steps(env, actions, render=True, seconds=seconds)
    return Timing(copies, rate, render_rate, steps, render_steps)


def run_env_bench(name: str, copies: list[int], seconds: float) -> dict[str, Any]:
    """Times the named environment at each number of copies and returns a result.

    Returns:
        {"schema", "kind": "bench-env", "metrics", "config", "data", "meta"}. metrics holds numbers only; the step
        counts in meta are in the order of data's copies.

    Raises:
        ValueError: if there is no environment of that name.
        ImportError: if the envs extra is not installed.
    """

    meta = run.run_metadata(torch.device("cpu"))
    timings = [time_copies(name, count, seconds) for count in copies]

    metrics = {}
    for timing in timings:
        metrics[f"steps_per_second_x{timing.copies}"] = timing.steps_per_second
        metrics[f"render_steps_per_second_x{timing.copies}"] = timing.render_steps_per_second

    return {
        "schema": run.SCHEMA,
        "kind": "bench-env",
        "metrics": metrics,
        "config": {"env": name, "run": {"name": name}},
        "data": {"copies": copies, "seconds": seconds},
        "meta": {
            **meta,
            "steps": [timing.steps for timing in timings],
            "render_steps": [timing.render_steps for timing in timings],
        },
    }


def summary(result: dict[str, Any]) -> str:
    """Returns a header and one line per number of copies, for people."""

    metrics, data = result["metrics"], result["data"]
    lines = [
        f"{result['config']['env']} on {result['meta']['device_name']}, {data['seconds']:g} s per measurement",
        f"{'copies':>6}  {'steps/s':>12}  {'steps/s with rendering':>22}",
    ]
    for copies in data["copies"]:
        rate, render_rate = metrics[f"steps_per_second_x{copies}"], metrics[f"render_steps_per_second_x{copies}"]
        lines.append(f"{copies:>6}  {rate:>12,.0f}  {render_rate:>22,.0f}")
    return "\n".join(lines)


def main() -> None:
    """Times the environment named on the command line, prints a summary and writes the result if asked."""

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help=f"the environment: {', '.join(envs.ENVS)}")
    parser.add_argument(
        "--copies", type=int, nargs="+", default=[1, 16, 256], help="copies to step together (default 1 16 256)"
    )
    parser.add_argument("--seconds", type=float, default=2.0, help="stepping time per measurement (default 2)")
    parser.add_argument("--out", type=pathlib.Path, help="write the result JSON here")
    args = parser.parse_args()

    if min(args.copies) < 1:
        parser.error("--copies must be at least 1.")
    if not 0 < args.seconds < float("inf"):
        parser.error("--seconds must be more than 0.")

    try:
        result = run_env_bench(args.name, args.copies, args.seconds)
    except (ImportError, ValueError) as error:
        parser.error(str(error))
    print(summary(result))
    if args.out is not None:
        run.write_result(result, args.out)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
