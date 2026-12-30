"""Evaluates a run and writes result-<kind>.json into its run directory.

Usage:
    jepa-playground eval <run_dir> [probe=knn,linear [k=20 epochs=100 ...]] [--device auto|cuda|mps|cpu]
    jepa-playground eval <run_dir> plan [planner=cem episodes=200 samples=300 env=pusht ...]
    jepa-playground eval <run_dir> rollout [horizon=5 ...]
    jepa-playground eval <run_dir> state_probe [ridge=1.0 env=pusht ...]
    jepa-playground eval <run_dir> analysis [episodes=200 frames=2000 env=pusht ...]
    jepa-playground eval <run_dir> agreement other=<run_dir> [episodes=200 ridge=1.0 ...]

The first runs kNN and linear probes on frozen features. The others need a world model: plan measures how often
planning reaches a goal taken from held-out episodes and how many starts are there already, rollout the error of
imagined latents by horizon, and state_probe how well a linear map reads the state from a latent. analysis writes state
probes and PCA of the latents for the viewer. agreement compares the latents of the run with those of the run in other=
on the same held-out frames. Any setting of the task or of its planner can be replaced. env= is needed only when the
run's config does not name its environment. A planner other than the default writes result-plan-<planner>.json.
plan searches for as many episodes at a time as batch_tokens= allows, and at least one. Lower it if memory runs out, and
then samples=.

checkpoint=<step> with any task but agreement evaluates the snapshot at that step, and checkpoint=all every snapshot of
the run, where logging.snapshot_every kept some. If a V-JEPA 2 run has the step in both phases, phase= says which; with
checkpoint=all it keeps to one. The result goes to snapshots/<step>/result-<kind>.json, or snapshots/<phase>-<step>/,
and its checkpoint_step is the step. The images for the viewer are only made without checkpoint=. A snapshot that
fails does not stop checkpoint=all: the others are still evaluated, and the command ends with an error that names it. A
result the chosen snapshots had before is moved to result-<kind>.json.old until the new one is written.
"""

import argparse
import logging
import pathlib
import sys
import traceback
from typing import Any

import torch

from jepa_playground import configure_logging, envs, planning, run, runtime, variants
from jepa_playground.config import apply_override
from jepa_playground.data import images
from jepa_playground.eval import agreement, analysis, features, probes, visualize, world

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
    # the LeWM evaluation's settings (its config/eval/pusht.yaml and tworoom.yaml), except episodes.
    "plan": {
        "env": None,
        **planning.SETTINGS,
        "episodes": 200,  # official: 50
        "goal_offset_steps": 25,
        "eval_budget": 50,
        "seed": 42,
    },
    "rollout": {"horizon": 5, "windows": 500, "seed": 0},
    "state_probe": {"env": None, "windows": 2000, "test_fraction": 0.2, "ridge": 1.0, "seed": 0},
    "analysis": analysis.SETTINGS,
    "agreement": agreement.SETTINGS,
}

PROBES = ("knn", "linear")
WORLD_TASKS = ("plan", "rollout", "state_probe", "analysis", "agreement")
CHOICES = ("checkpoint", "phase")
DEFAULT_TASK = "probe=knn,linear"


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


def world_settings(task: str, overrides: list[str]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Returns the kind of result that one of WORLD_TASKS writes, its settings and those of its planner.

    Raises:
        ValueError: if an override is refused, env names no environment or other= is missing.
    """

    settings = dict(SETTINGS[task])
    planner_settings: dict[str, Any] = {}
    if task == "plan":
        settings, planner_settings = planning.read_settings(settings, overrides)
    else:
        for override in overrides:
            # YAML reads an empty value as null, so it is quoted to reach the refusal of a missing other= below.
            apply_override(settings, 'other=""' if override == "other=" else override)
    if settings.get("env") is not None and settings["env"] not in envs.ENVS:
        raise ValueError(f"env is {settings['env']!r}; give env= one of: {', '.join(envs.ENVS)}.")
    if settings.get("other") == "":
        raise ValueError("agreement compares two runs; give other=<run_dir>.")
    # the default planner's result is the run's planning result; another planner's is kept beside it.
    planner = settings.get("planner")
    kind = task if planner == SETTINGS[task].get("planner") else f"{task}-{planner}"
    return kind, settings, planner_settings


def fit_to_run(config: dict[str, Any], task: str, settings: dict[str, Any]) -> None:
    """Sets the env of a world task's settings, in place, to the run's if it is None.

    Raises:
        ValueError: if the config's variant is not a world model, its predictor cannot plan and the task is plan, or
            neither names an environment the task needs.
    """

    method = variants.method(config)
    if method.load_world_model is None or method.held_out_episodes is None:
        raise ValueError(f"variant {config['variant']} is not a world model, so it has no {task} evaluation.")
    if task == "plan":
        planning.check_predictor(config)
    if "env" in settings and settings["env"] is None:
        settings["env"] = method.env(config)
        if settings["env"] is None:
            raise ValueError(
                f"the run's config does not name its environment; give env= one of: {', '.join(envs.ENVS)}."
            )


def read_task(words: list[str]) -> tuple[list[str], dict[str, str]]:
    """Returns (the task and its overrides, the CHOICES among the words of a command line after the run).

    Raises:
        ValueError: if there is no such task, or it does not take the CHOICES given.
    """

    chosen = {key: value for key, _, value in (word.partition("=") for word in words) if key in CHOICES}
    task = [word for word in words if word.partition("=")[0] not in CHOICES] or [DEFAULT_TASK]
    if task[0] not in WORLD_TASKS and (
        not task[0].startswith("probe=") or any(kind not in PROBES for kind in probe_names(task))
    ):
        raise ValueError(
            f"task is {' '.join(task)!r}; use probe= with one or more of {', '.join(PROBES)}, "
            f"or one of: {', '.join(WORLD_TASKS)}."
        )
    if task[0] == "agreement" and chosen:
        raise ValueError("agreement compares the final checkpoints of two runs, so it takes no checkpoint= or phase=.")
    return task, chosen


def probe_names(task: list[str]) -> list[str]:
    """Returns the probes that a task of `read_task` names."""

    return task[0].removeprefix("probe=").split(",")


def recorded_settings(settings: dict[str, Any], planner_settings: dict[str, Any]) -> dict[str, Any]:
    """Returns the settings a result of a world task records: all but batch_tokens, which only bounds memory."""

    return {key: value for key, value in {**settings, **planner_settings}.items() if key != "batch_tokens"}


def result_settings(config: dict[str, Any], task: list[str]) -> dict[str, dict[str, Any]]:
    """Returns the settings that each result of a task of `read_task` records for a run of config, by its kind.

    A None among them may be recorded as the value it stands for, as analysis does with stride.

    Raises:
        ValueError: if an override is refused, or a run of config cannot be evaluated with the task.
    """

    if task[0] not in WORLD_TASKS:
        features.check_source(config, "test")
        return probe_settings(probe_names(task), task[1:])
    kind, settings, planner_settings = world_settings(task[0], task[1:])
    fit_to_run(config, task[0], settings)
    return {kind: recorded_settings(settings, planner_settings)}


def names_checkpoint(checkpoint: str) -> bool:
    """Returns whether checkpoint is of the form that checkpoint= takes, a step or all."""

    return checkpoint == "all" or checkpoint.isdecimal()


def chosen_checkpoints(run_dir: pathlib.Path, checkpoint: str | None, phase: str | None) -> list[str]:
    """Returns the checkpoints in run_dir that checkpoint= and phase= ask for, by name, in the order of training.

    Raises:
        FileNotFoundError: if checkpoint is given and run_dir has no config.yaml.
        ValueError: if the run has no such snapshot, or has the step in more than one phase and phase is None.
    """

    if checkpoint is None:
        if phase is not None:
            raise ValueError(f"phase={phase} chooses between snapshots; give checkpoint=<step> or checkpoint=all too.")
        return ["ckpt.pt"]
    snapshots = run.snapshots(run_dir)
    if not snapshots:
        raise ValueError(
            f"{run_dir} has no snapshots. Train with logging.snapshot_every=1 to save one after every epoch, or leave "
            f"checkpoint= out to evaluate ckpt.pt. A finished run does not train again, so delete {run_dir} first."
        )

    steps: dict[str | None, list[str]] = {}
    for in_phase, step in snapshots:
        steps.setdefault(in_phase, []).append(str(step))
    listed = "; ".join(f"{in_phase or 'step'} {', '.join(found)}" for in_phase, found in steps.items())
    if phase is not None and phase not in steps:
        raise ValueError(f"phase is {phase!r}, which has no snapshot. The run's snapshots: {listed}.")
    mine = {key: name for key, name in snapshots.items() if phase in (None, key[0])}
    if checkpoint == "all":
        return list(mine.values())
    if not names_checkpoint(checkpoint):
        raise ValueError(f"checkpoint is {checkpoint!r}; give a step or all. The run's snapshots: {listed}.")
    names = [name for (_, step), name in mine.items() if step == int(checkpoint)]
    if not names:
        at = checkpoint if phase is None else f"{checkpoint} of {phase}"
        raise ValueError(f"there is no snapshot at step {at}. The run's snapshots: {listed}.")
    if len(names) > 1:
        raise ValueError(f"step {checkpoint} is in more than one phase; add phase=. The run's snapshots: {listed}.")
    return names


def snapshot_label(name: str) -> str:
    """Returns the snapshot name as it is printed, e.g. "pretrain step 4"."""

    phase, _, step = pathlib.PurePath(name).stem.rpartition("-")
    return f"{phase} step {int(step)}".strip()


def measured_at(checkpoint: dict[str, Any], name: str) -> dict[str, Any]:
    """Returns what a result's data says of the checkpoint it was measured on."""

    at = {"checkpoint_epoch": checkpoint["epoch"], "checkpoint_step": checkpoint["step"]}
    if name == "ckpt.pt":
        return at
    # the last snapshot has the step of ckpt.pt, and without this the two would be averaged as two seeds.
    at["snapshot"] = True
    return {**at, "checkpoint_phase": checkpoint["phase"]} if "phase" in checkpoint else at


def result_files(run_dir: pathlib.Path, name: str, kind: str) -> tuple[pathlib.Path, pathlib.Path]:
    """Returns the result file of kind for the checkpoint name in run_dir, and where `set_aside` moves it."""

    file = run.evaluation_dir(run_dir, name) / f"result-{kind}.json"
    return file, file.with_name(f"{file.name}.old")


def set_aside(run_dir: pathlib.Path, names: list[str], kinds: list[str]) -> None:
    """Moves the earlier results of the checkpoints names, so that one without a new result shows none."""

    for name in names:
        for kind in kinds:
            file, old = result_files(run_dir, name, kind)
            if file.exists():
                file.replace(old)


def write(result: dict[str, Any], run_dir: pathlib.Path, name: str, label: str) -> None:
    """Writes the result of the checkpoint name in run_dir and prints a line that starts with label."""

    path, old = result_files(run_dir, name, result["kind"])
    run.write_result(result, path)
    old.unlink(missing_ok=True)
    if name != "ckpt.pt":
        label = f"{snapshot_label(name)} {label}"
    metrics = {key: f"{key} {value:.4g}" for key, value in result["metrics"].items()}
    if "episodes" in result:
        successes = [episode["success"] for episode in result["episodes"]]
        low, high = world.wilson(sum(successes), len(successes))
        metrics["success_rate"] += f" (95% interval {low:.4g} to {high:.4g})"
    print(f"{label}: {', '.join(metrics.values())}, wrote {path}")


def probe(
    name: str,
    settings: dict[str, Any],
    train: tuple[torch.Tensor, torch.Tensor],
    test: tuple[torch.Tensor, torch.Tensor],
    num_classes: int,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, float]]:
    """Returns the metrics of probe name on (features, labels) pairs, and the settings it chose itself."""

    if name == "knn":
        return {"accuracy": probes.knn_accuracy(*train, *test, num_classes, **settings, device=device)}, {}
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


def log_images(
    run_dir: pathlib.Path,
    config: dict[str, Any],
    step: int,
    train: tuple[torch.Tensor, torch.Tensor],
    test: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Logs the images the viewer shows of the features of ckpt.pt, saved at step."""

    run.log_image(run_dir, "projection", step, visualize.projection(*test))

    def drawn(kind: str) -> bool:
        file = run.media_file(run_dir, kind, step)
        # a resumed training drops the index lines of the images drawn after its checkpoint.
        indexed = file.relative_to(run_dir).as_posix() in (run_dir / "media.jsonl").read_text()
        return file.is_file() and indexed and file.stat().st_mtime_ns >= (run_dir / "ckpt.pt").stat().st_mtime_ns

    # t-SNE is slow and the neighbours image reads the data, so each is skipped when the checkpoint's is drawn.
    if not drawn("tsne"):
        try:
            run.log_image(run_dir, "tsne", step, visualize.tsne(*test))
        except ImportError:
            logger.warning("no t-SNE image without scikit-learn; install the tsne extra for one")
    if not drawn("neighbours"):
        log_neighbours(run_dir, config, step, train, test)
    visualize.log_spectrum(run_dir, step, test[0], "test_spectrum")


def run_probes(
    run_dir: pathlib.Path,
    settings: dict[str, dict[str, Any]],
    trained: tuple[dict[str, Any], dict[str, Any]],
    train: tuple[torch.Tensor, torch.Tensor],
    test: tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
    name: str,
) -> None:
    """Runs each probe in settings on the features of the checkpoint name in run_dir and writes its result.

    Args:
        trained: the run's config and that checkpoint, from `run.load_trained`.
    """

    config, checkpoint = trained
    num_classes = features.run_num_classes(run_dir, name)
    data = {
        "train_size": len(train[0]),
        "test_size": len(test[0]),
        "feature_dimension": train[0].shape[1],
        "num_classes": num_classes,
        **measured_at(checkpoint, name),
    }
    if name == "ckpt.pt":
        log_images(run_dir, config, checkpoint["step"], train, test)
    for kind, chosen in settings.items():
        metrics, picked = probe(kind, chosen, train, test, num_classes, device)
        result = {
            "schema": run.SCHEMA,
            "kind": kind,
            "metrics": metrics,
            "config": config,
            "data": {**data, **chosen},
            # add what the probe picked here and not to data, or seeds that picked differently would not be averaged.
            "meta": {**run.run_metadata(device), **picked},
        }
        write(result, run_dir, name, kind)


def world_task(
    run_dir: pathlib.Path,
    task: str,
    chosen: tuple[str, dict[str, Any], dict[str, Any]],
    device: torch.device,
    name: str = "ckpt.pt",
) -> dict[str, Any]:
    """Runs one of WORLD_TASKS on the world model of the checkpoint name in run_dir and returns its result.

    Args:
        chosen: the kind of result and the settings, from `world_settings`.

    Raises:
        FileNotFoundError: if run_dir has no config.yaml or no such checkpoint.
        ValueError: if the variant is not a world model or the data is too small.
    """

    kind, settings, planner_settings = chosen[0], dict(chosen[1]), chosen[2]
    config, checkpoint = run.load_trained(run_dir, name)
    fit_to_run(config, task, settings)
    method = variants.method(config)
    held_out_episodes = method.held_out_episodes
    assert method.load_world_model is not None and held_out_episodes is not None
    recorded = recorded_settings(settings, planner_settings)

    def result(metrics: dict[str, Any], data: dict[str, Any] = recorded) -> dict[str, Any]:
        return {
            "schema": run.SCHEMA,
            "kind": kind,
            "metrics": metrics,
            "config": config,
            "data": {**data, **measured_at(checkpoint, name)},
            "meta": run.run_metadata(device),
        }

    if task == "analysis":
        written = analysis.run_analysis(run_dir, settings, device, (config, checkpoint), name)
        return result(written["metrics"], written["settings"])
    if task == "agreement":
        return result(agreement.run_agreement(run_dir, settings, device, (config, checkpoint)))
    model = method.load_world_model(config, checkpoint, device)
    if task == "plan":
        # windows of two steps leave the frames between the start and the goal unread.
        dataset = held_out_episodes(config, 2, settings["goal_offset_steps"])
        shown_in = run_dir if name == "ckpt.pt" else None  # the viewer shows the planning logged last
        metrics, planned = world.plan_episodes(model, dataset, settings, planner_settings, device, shown_in)
        return {**result(metrics), "episodes": planned}
    if task == "rollout":
        dataset = held_out_episodes(config, settings["horizon"] + 1, model.action_block)
        metrics = world.rollout_error(model, dataset, settings, device)
    else:
        metrics = world.state_probe(model, held_out_episodes(config, 1, 1), settings, device)
    return result(metrics)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Adds the command's arguments to parser. Read them with parse_intermixed_args, so settings may follow --device."""

    parser.add_argument("run_dir", type=pathlib.Path, help="a run directory, e.g. runs/ijepa_cifar10")
    parser.add_argument(
        "task",
        nargs="*",
        default=[DEFAULT_TASK],
        help="probe=knn,linear (default), or plan, rollout, state_probe, analysis or agreement, each followed by "
        "settings as key=value; checkpoint=<step> or checkpoint=all evaluates snapshots, phase= those of one phase",
    )
    parser.add_argument(
        "--device", choices=("auto", "cuda", "mps", "cpu"), default="auto", help="where the probes run (default auto)"
    )


def main() -> None:
    """Runs the probes or the world-model task asked for, and writes and prints each result."""

    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    args = parser.parse_intermixed_args()

    try:
        device = runtime.pick_device(args.device)
    except RuntimeError as error:
        parser.error(str(error))

    settings: dict[str, dict[str, Any]] = {}
    try:
        task, chosen = read_task(args.task)
        if task[0] in WORLD_TASKS:
            asked = world_settings(task[0], task[1:])
            kinds = [asked[0]]
        else:
            kinds = probe_names(task)
            settings = probe_settings(kinds, task[1:])
        checkpoints = chosen_checkpoints(args.run_dir, chosen.get("checkpoint"), chosen.get("phase"))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    def evaluate(name: str) -> None:
        if task[0] in WORLD_TASKS:
            write(world_task(args.run_dir, task[0], asked, device, name), args.run_dir, name, task[0])
            return
        # test first: a run that held no videos out refuses before the longer train extraction.
        trained = run.load_trained(args.run_dir, name)
        test = features.run_features(args.run_dir, "test", device, trained, name)
        train = features.run_features(args.run_dir, "train", device, trained, name)
        run_probes(args.run_dir, settings, trained, train, test, device, name)

    if "checkpoint" in chosen:
        set_aside(args.run_dir, checkpoints, kinds)
    failed: dict[str, list[str]] = {}
    for name in checkpoints:
        try:
            evaluate(name)
        except Exception as error:
            foreseen = isinstance(error, FileNotFoundError | ImportError | ValueError)  # ImportError: a missing extra
            if chosen.get("checkpoint") != "all":
                if foreseen:
                    parser.error(str(error))
                raise
            print(f"{snapshot_label(name)} failed", flush=True)
            if not foreseen:
                traceback.print_exc()
            failed.setdefault(str(error) or type(error).__name__, []).append(snapshot_label(name))
    if chosen.get("checkpoint") == "all":
        count = sum(map(len, failed.values()))
        print(f"snapshots evaluated: {len(checkpoints) - count}" + (f", failed: {count}" if failed else ""), flush=True)
    if failed:
        reasons = "".join(f"\n  {', '.join(labels)}: {reason}" for reason, labels in failed.items())
        sys.exit(f"{parser.prog}: these snapshots failed:{reasons}")


if __name__ == "__main__":
    main()
