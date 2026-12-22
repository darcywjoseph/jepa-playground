"""Evaluates a run and writes result-<kind>.json into its run directory.

Usage:
    jepa-playground eval <run_dir> [probe=knn,linear] [k=20 epochs=100 ...] [--device auto|cuda|mps|cpu]
    jepa-playground eval <run_dir> plan [planner=cem episodes=50 samples=300 env=pusht ...]
    jepa-playground eval <run_dir> rollout [horizon=5 ...]
    jepa-playground eval <run_dir> state_probe [ridge=1.0 env=pusht ...]
    jepa-playground eval <run_dir> analysis [episodes=200 frames=2000 env=pusht ...]

The first runs kNN and linear probes on frozen features. The others need a world model: plan measures how often
planning reaches a goal taken from held-out episodes, rollout the error of imagined latents by horizon, and state_probe
how well a linear map reads the state from a latent. analysis writes state probes and PCA of the latents for the
viewer. Any setting of the task or of its planner can be replaced. env= is needed only when the run's config does not
name its environment. A planner other than the default writes result-plan-<planner>.json.
"""

import argparse
import inspect
import logging
import pathlib
from typing import Any

import torch

from jepa_playground import configure_logging, envs, run, runtime, variants
from jepa_playground.config import apply_override
from jepa_playground.data import images
from jepa_playground.eval import analysis, features, probes, visualize, world
from jepa_playground.planners import PLANNERS

logger = logging.getLogger(__name__)

SETTINGS: dict[str, dict[str, Any]] = {
    "knn": {"k": 20, "temperature": 0.07},
    "linear": {
        "lrs": (0.01, 0.03, 0.1, 0.3, 1.0, 3.0),
        "weight_decays": (0.0, 1e-5, 1e-4, 1e-3),
        "epochs": 100,
        "batch_size": 1024,
        "val_fraction": 0.1,
        "seed": 0,
    },
    # the LeWM evaluation's settings (its config/eval/pusht.yaml and tworoom.yaml).
    "plan": {
        "env": None,
        "planner": "cem",
        "episodes": 50,
        "horizon": 5,
        "receding_horizon": 5,
        "goal_offset_steps": 25,
        "eval_budget": 50,
        "seed": 42,
        "action_prior": "dataset",  # dataset | range: where the search for actions starts
    },
    "rollout": {"horizon": 5, "windows": 500, "seed": 0},
    "state_probe": {"env": None, "windows": 2000, "test_fraction": 0.2, "ridge": 1.0, "seed": 0},
    "analysis": analysis.SETTINGS,
}

PROBES = ("knn", "linear")
WORLD_TASKS = ("plan", "rollout", "state_probe", "analysis")


def probe_settings(names: list[str], overrides: list[str]) -> dict[str, dict[str, Any]]:
    """Returns the SETTINGS of each probe in names, with every key=value override applied to the probes that take it.

    Raises:
        ValueError: if an override names a setting none of the probes has, or its value does not fit.
    """

    settings = {name: dict(SETTINGS[name]) for name in names}
    for override in overrides:
        key = override.partition("=")[0]
        takers = [chosen for chosen in settings.values() if key in chosen]
        if not takers:
            known = ", ".join(sorted(name for chosen in settings.values() for name in chosen))
            raise ValueError(f"probe={','.join(names)} has no setting {key!r}. Its settings: {known}.")
        for chosen in takers:
            apply_override(chosen, override)
    return settings


def probe(
    name: str,
    settings: dict[str, Any],
    train: tuple[torch.Tensor, torch.Tensor],
    test: tuple[torch.Tensor, torch.Tensor],
    num_classes: int,
    device: torch.device,
) -> dict[str, float]:
    """Returns the metrics of probe name, run with settings on (features, labels) pairs."""

    if name == "knn":
        return {"accuracy": probes.knn_accuracy(*train, *test, num_classes, **settings, device=device)}
    return probes.linear_probe(*train, *test, num_classes, **settings, device=device)


def log_neighbours(
    run_dir: pathlib.Path,
    config: dict[str, Any],
    step: int,
    train: tuple[torch.Tensor, torch.Tensor],
    test: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Reads the run's data and logs the neighbours image of its features, or warns if the data cannot be read."""

    load_split, phase = variants.method(config).load_split, variants.final_phase(config)
    assert load_split is not None
    try:
        train_data, test_data = (load_split(config, split, phase).dataset for split in ("train", "test"))
    except (OSError, RuntimeError, ValueError) as error:
        logger.warning(f"no neighbours image, the run's data could not be read: {error}")
        return
    source = images.IMAGE_DATASETS.get(config["data"].get("dataset"))
    stats = (source.mean, source.std) if source else ()
    visualize.log_neighbours(run_dir, step, train, test, train_data, test_data, stats)


def world_task(run_dir: pathlib.Path, task: str, overrides: list[str], device: torch.device) -> dict[str, Any]:
    """Runs one of WORLD_TASKS on the run's world model and returns its result.

    Raises:
        FileNotFoundError: if run_dir has no config.yaml or no ckpt.pt.
        ValueError: if an override is refused, the variant is not a world model or the data is too small.
    """

    settings = dict(SETTINGS[task])
    planner_settings: dict[str, Any] = {}
    if task == "plan":
        default = SETTINGS["plan"]["planner"]
        name = next((text.removeprefix("planner=") for text in overrides if text.startswith("planner=")), default)
        if name not in PLANNERS:
            raise ValueError(f"planner is {name!r}; choose from {', '.join(PLANNERS)}.")
        parameters = inspect.signature(PLANNERS[name]).parameters.values()
        planner_settings = {p.name: p.default for p in parameters if p.kind is p.KEYWORD_ONLY and p.name != "num_envs"}
    merged = {**settings, **planner_settings}
    for override in overrides:
        apply_override(merged, override)
    settings = {key: merged[key] for key in settings}
    planner_settings = {key: merged[key] for key in planner_settings}
    if task == "plan" and settings["action_prior"] not in ("dataset", "range"):
        raise ValueError(f"action_prior is {settings['action_prior']!r}; use dataset or range.")
    if settings.get("env") is not None and settings["env"] not in envs.ENVS:
        raise ValueError(f"env is {settings['env']!r}; give env= one of: {', '.join(envs.ENVS)}.")

    config, checkpoint = run.load_trained(run_dir)
    method = variants.method(config)
    if method.load_world_model is None or method.held_out_episodes is None:
        raise ValueError(f"variant {config['variant']} is not a world model, so it has no {task} evaluation.")
    held_out_episodes = method.held_out_episodes
    if "env" in settings and settings["env"] is None:
        settings["env"] = merged["env"] = method.env(config)
        if settings["env"] is None:
            raise ValueError(
                f"the run's config does not name its environment; give env= one of: {', '.join(envs.ENVS)}."
            )

    # the default planner's result is the run's planning result; another planner's is kept beside it.
    kind = task if task != "plan" or name == SETTINGS["plan"]["planner"] else f"plan-{name}"

    def result(metrics: dict[str, Any], data: dict[str, Any] = merged) -> dict[str, Any]:
        return {
            "schema": run.SCHEMA,
            "kind": kind,
            "metrics": metrics,
            "config": config,
            "data": {**data, "checkpoint_epoch": checkpoint["epoch"], "checkpoint_step": checkpoint["step"]},
            "meta": run.run_metadata(device),
        }

    if task == "analysis":
        written = analysis.run_analysis(run_dir, settings, device, (config, checkpoint))
        return result(written["metrics"], written["settings"])
    model = method.load_world_model(config, checkpoint, device)
    if task == "plan":
        dataset = held_out_episodes(config, settings["goal_offset_steps"] + 1, 1)
        metrics = world.plan_episodes(model, dataset, settings, planner_settings, device, run_dir)
    elif task == "rollout":
        dataset = held_out_episodes(config, settings["horizon"] + 1, model.action_block)
        metrics = world.rollout_error(model, dataset, settings, device)
    else:
        metrics = world.state_probe(model, held_out_episodes(config, 1, 1), settings, device)
    return result(metrics)


def main() -> None:
    """Runs the probes or the world-model task asked for, and writes and prints each result."""

    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=pathlib.Path, help="a run directory, e.g. runs/ijepa_cifar10")
    parser.add_argument(
        "task",
        nargs="*",
        default=["probe=knn,linear"],
        help="probe=knn,linear (default), or plan, rollout, state_probe or analysis, each followed by settings as "
        "key=value",
    )
    parser.add_argument(
        "--device", choices=("auto", "cuda", "mps", "cpu"), default="auto", help="where the probes run (default auto)"
    )
    args = parser.parse_args()

    try:
        device = runtime.pick_device(args.device)
    except RuntimeError as error:
        parser.error(str(error))

    if args.task[0] in WORLD_TASKS:
        try:
            result = world_task(args.run_dir, args.task[0], args.task[1:], device)
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
        path = args.run_dir / f"result-{result['kind']}.json"
        run.write_result(result, path)
        summary = ", ".join(f"{key} {value:.4g}" for key, value in result["metrics"].items())
        print(f"{args.task[0]}: {summary}, wrote {path}")
        return

    names = args.task[0].removeprefix("probe=").split(",")
    if not args.task[0].startswith("probe=") or any(name not in PROBES for name in names):
        parser.error(
            f"task is {' '.join(args.task)!r}; use probe= with one or more of {', '.join(PROBES)}, "
            f"or one of: {', '.join(WORLD_TASKS)}."
        )
    try:
        settings = probe_settings(names, args.task[1:])
    except ValueError as error:
        parser.error(str(error))

    try:
        # test first: a run that held no videos out refuses before the longer train extraction.
        config, checkpoint = trained = run.load_trained(args.run_dir)
        test = features.run_features(args.run_dir, "test", device, trained)
        train = features.run_features(args.run_dir, "train", device, trained)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    num_classes = features.run_num_classes(args.run_dir)
    data = {
        "train_size": len(train[0]),
        "test_size": len(test[0]),
        "feature_dimension": train[0].shape[1],
        "num_classes": num_classes,
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_step": checkpoint["step"],
    }
    step = checkpoint["step"]
    run.log_image(args.run_dir, "projection", step, visualize.projection(*test))
    try:
        run.log_image(args.run_dir, "tsne", step, visualize.tsne(*test))
    except ImportError:
        logger.warning("no t-SNE image without scikit-learn; install the tsne extra for one")
    drawn = run.media_file(args.run_dir, "neighbours", step)
    # the data is read only to draw this image. Skip it when the checkpoint's image is already drawn.
    if not drawn.is_file() or drawn.stat().st_mtime_ns < (args.run_dir / "ckpt.pt").stat().st_mtime_ns:
        log_neighbours(args.run_dir, config, step, train, test)
    visualize.log_spectrum(args.run_dir, step, test[0], "test_spectrum")
    for name in names:
        metrics = probe(name, settings[name], train, test, num_classes, device)
        result = {
            "schema": run.SCHEMA,
            "kind": name,
            "metrics": metrics,
            "config": config,
            "data": {**data, **settings[name]},
            "meta": run.run_metadata(device),
        }
        path = args.run_dir / f"result-{name}.json"
        run.write_result(result, path)
        print(f"{name}: {', '.join(f'{key} {value:.4g}' for key, value in metrics.items())}, wrote {path}")


if __name__ == "__main__":
    main()
