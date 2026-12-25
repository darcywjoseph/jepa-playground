"""Checks that the working tree ships the settings of a base commit and trains every method to the same numbers."""

import argparse
import collections
import concurrent.futures
import contextlib
import fnmatch
import itertools
import json
import os
import pathlib
import signal
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Collection, Iterable, Iterator, Set
from typing import Any

import torch
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]

Weight = tuple[torch.dtype, torch.Size, bytes]

POSITION = ("phase", "epoch", "step")

LOAD_CONFIGS = """
import json
from jepa_playground.config import config_files, load_config
print(json.dumps({name: load_config(name) for name in config_files()}))
"""

COMMON = "runtime.device=cpu logging.log_every=7 logging.diagnostics_every=37 logging.snapshot_every=17"
FAKE_DATA = "data.fake_data=true data.num_workers=0"
PROBES = "eval.online_probe=true eval.probe_lr=0.02"
RATES = "optimization.start_lr=3e-4 optimization.lr=3e-3 optimization.final_lr=2e-5 optimization.weight_decay=0.06"
SCHEDULE = f"{RATES} optimization.warmup_fraction=0.23"
CROP = "data.augmentations.random_resized_crop.scale=[0.35,0.93]"
VIDEO = f"""{CROP} data.augmentations.random_resized_crop.ratio=[0.8,1.3]
    data.augmentations.random_horizontal_flip.p=0.45 data.test_fraction=0.21 data.frameskip=20
    model.image_size=65 model.patch_size=13 model.tubelet_size=9 model.embedding_dimension=48 model.depth=2
    model.num_heads=8 model.predictor_dimension=144 model.predictor_num_heads=24 model.predictor_depth=5
    eval.knn_every=10 views.num_target_blocks=[15,3] views.spatial_scales=[0.07,0.4]
    views.target_aspect_ratio=[0.7,1.6] views.min_keep=12"""

# The odd values are deliberate. No two settings in a run share a number and none has its shipped value, so code that
# reads the wrong setting or falls back to a default trains differently. `ambiguous` checks this.
JOBS = {
    "ijepa": f"""ijepa/cifar10_IJEPA {COMMON} {FAKE_DATA} {PROBES} {SCHEDULE} {CROP} data.batch_size=100
        model.image_size=72 model.patch_size=9 model.embedding_dimension=24 model.depth=2 model.num_heads=8
        model.predictor_dimension=36 model.predictor_num_heads=12 model.predictor_depth=5
        views.num_target_blocks=3 views.target_scale=[0.12,0.18] views.target_aspect_ratio=[0.7,1.6]
        views.context_scale=[0.8,0.95] views.min_keep=10
        optimization.epochs=6 optimization.final_weight_decay=0.3 eval.knn_every=4""",
    "vjepa": f"""vjepa/kinetics400_VJEPA {COMMON} {FAKE_DATA} {PROBES} {SCHEDULE} {VIDEO}
        data.batch_size=4 model.num_frames=18
        optimization.epochs=11 optimization.schedule_scale=1.4 optimization.final_weight_decay=0.3""",
    "vjepa2": f"""vjepa2/kinetics400_VJEPA2 {COMMON} {FAKE_DATA} {PROBES} {RATES} {VIDEO}
        phases.pretrain.num_frames=18 phases.pretrain.batch_size=4 phases.pretrain.epochs=11
        phases.pretrain.warmup_fraction=0.23
        phases.cooldown.num_frames=27 phases.cooldown.batch_size=6 phases.cooldown.epochs=14""",
    "lejepa": f"""lejepa/cifar10_LeJEPA {COMMON} {FAKE_DATA} {PROBES} {SCHEDULE} {CROP}
        data.batch_size=60 views.num_views=3 model.linear_head_dimension=40
        data.augmentations.color_jitter.brightness=0.7 data.augmentations.color_jitter.contrast=0.6
        data.augmentations.color_jitter.saturation=0.5 data.augmentations.color_jitter.hue=0.15
        data.augmentations.color_jitter.p=0.75 data.augmentations.random_grayscale.p=0.25
        data.augmentations.gaussian_blur.kernel_size=9 data.augmentations.gaussian_blur.sigma=[0.4,1.7]
        data.augmentations.gaussian_blur.p=0.55 data.augmentations.random_solarize.threshold=90
        data.augmentations.random_solarize.p=0.33 data.augmentations.random_horizontal_flip.p=0.45
        model.image_size=50 model.patch_size=10 model.embedding_dimension=24 model.depth=5 model.num_heads=8
        model.drop_path=0.3
        optimization.epochs=4 eval.knn_every=2""",
    "lewm": f"""lewm/pusht_LeWM {COMMON} {FAKE_DATA} {SCHEDULE}
        data.frameskip=6 data.test_fraction=0.31 data.batch_size=28
        model.image_size=33 model.patch_size=11 model.embedding_dimension=24 model.depth=4 model.num_heads=8
        model.norm_eps=1e-3 model.action_dimension=14
        optimization.epochs=12""",
    "vjepa2_ac": f"""vjepa2/toy_VJEPA2_AC {COMMON} {SCHEDULE} encoder_checkpoint=null
        data.num_episodes=25 data.num_frames=9 data.batch_size=8 data.held_out_episodes=13 data.held_out_frames=12
        model.patch_size=16 model.tubelet_size=6 model.embedding_dimension=24 model.depth=2 model.num_heads=4
        model.predictor_dimension=60 model.predictor_num_heads=10 model.predictor_depth=5
        loss.auto_steps=3 optimization.epochs=11 optimization.decay_fraction=0.41""",
}

WORKERS = "data.num_workers=2"
EMA = "optimization.ema=[0.9,0.97]"
SIGREG = "loss.regularizer=sigreg loss.regularizer_weight=0.13"
SLICES = "loss.sigreg_num_slices=70"
VICREG = "loss.regularizer=vicreg loss.regularizer_weight=0.13"
PROJECTOR = "model.projector=mlp model.projector_hidden=[44,28] model.projector_dimension=22"
PROJECTED = "model.projector_dimension=20"
BOTH_VIEWS = f"""{SIGREG} {SLICES} loss.regularizer_input=context_and_target loss.target=backprop {PROJECTOR}
    model.projector_activation=relu"""
CLIP = "optimization.grad_clip=0.16"
REAL_IMAGES = "data.fake_data=false data.data_dir={data}/.. optimization.max_steps=15"
CAUSAL_ADALN = """model.predictor_depth=5 model.predictor_num_heads=9 model.predictor_head_dimension=10
    model.predictor_mlp_dimension=48 model.predictor_dropout=0.2 model.predictor_output_hidden=52"""
# Episodes train at the size they were stored at, so the patches are huge to keep this cheap.
REAL_EPISODES = f"""data.fake_data=false data.path={{data}} model.image_size=224 model.patch_size=56
    model.action_dimension=2 optimization.max_steps=15 {SIGREG} {SLICES} {CLIP}"""

# At most one run per method uses workers, because macOS takes five seconds to stop each one.
RUNS = {
    "ijepa": {
        "shipped": f"{EMA} {WORKERS}",
        "sigreg": f"{SIGREG} {SLICES} loss.target=stopgrad loss.prediction=mse data.dataset=cifar100",
        "vicreg": f"{VICREG} loss.target=backprop data.dataset=imagenette",
        # Small enough that the context often has to be redrawn.
        "masks": f"{EMA} views.min_keep=20 views.context_scale=[0.42,0.62]",
        "projector": f"{EMA} {PROJECTOR} loss.target_normalization=none",
        "both_views": BOTH_VIEWS,
        "cifar10": f"{EMA} {REAL_IMAGES} model.image_size=45 eval.knn_every=1",
        "cifar100": f"{EMA} {REAL_IMAGES} model.image_size=45 data.dataset=cifar100",
    },
    "vjepa": {
        "shipped": EMA,
        "sigreg": f"{SIGREG} {SLICES} loss.target=backprop loss.prediction=mse",
        "vicreg": f"{VICREG} loss.target=stopgrad",
        "projector": f"{EMA} {PROJECTOR} loss.target_normalization=none",
        "both_views": BOTH_VIEWS,
        "kinetics": f"{EMA} data.fake_data=false data.data_dir={{data}} data.frameskip=6 optimization.max_steps=19",
    },
    "vjepa2": {
        "shipped": "optimization.ema=0.9",
        "sigreg": f"{SIGREG} {SLICES} loss.target=stopgrad phases.pretrain.max_steps=19",
        "vicreg": f"{VICREG} loss.target=backprop phases.cooldown.max_steps=19",
        "projector": f"optimization.ema=0.9 {PROJECTOR} loss.target_normalization=none",
        "both_views": BOTH_VIEWS,
    },
    "lejepa": {
        "shipped": f"{SIGREG} {SLICES} {PROJECTED} {WORKERS} model.projector_hidden=[36,30]",
        "vicreg": f"{VICREG} {PROJECTED} model.projector_hidden=[36,30] model.pool=mean",
        "none": f"""loss.regularizer=none {PROJECTED} model.projector_hidden=[36,30] model.learned_positions=false
            optimization.max_steps=25""",
        "imagenette": f"""{SIGREG} {SLICES} {PROJECTED} model.projector_hidden=[36,30] {REAL_IMAGES}
            data.dataset=imagenette""",
        "stopgrad": f"""{SIGREG} {SLICES} {PROJECTED} model.projector_hidden=[44,28]
            model.projector_activation=gelu loss.target=stopgrad loss.prediction=smooth_l1
            loss.target_normalization=layer_norm""",
        "no_projector": f"{VICREG} model.projector=none model.pool=mean loss.prediction=l1",
    },
    "lewm": {
        "shipped": f"{SIGREG} {SLICES} {CLIP} {WORKERS} {CAUSAL_ADALN}",
        "vicreg": f"{VICREG} {CLIP} {CAUSAL_ADALN}",
        "none": f"loss.regularizer=none optimization.grad_clip=null {CAUSAL_ADALN}",
        "no_predictor": f"{SIGREG} {SLICES} {CLIP} model.predictor=none data.frameskip=9",
        "pusht": f"{REAL_EPISODES} {CAUSAL_ADALN}",
        "tworoom": f"{REAL_EPISODES} {CAUSAL_ADALN}",
        "stopgrad": f"""{SIGREG} {SLICES} {CLIP} {CAUSAL_ADALN} views.num_frames=3 model.projector_hidden=[44,26]
            model.projector_activation=relu model.projector_dimension=20 loss.regularizer_input=context
            loss.target=stopgrad loss.prediction=smooth_l1 loss.target_normalization=layer_norm""",
        "no_projector": f"""{VICREG} {CLIP} {CAUSAL_ADALN} views.num_frames=3 model.projector=none model.pool=mean
            loss.prediction=l1""",
    },
    "vjepa2_ac": {"shipped": "", "smooth_l1": "loss.prediction=smooth_l1"},
}

# Globs under --data that a run needs. The first one's match replaces {data} in its arguments.
DATA = {
    "ijepa cifar10": ("cifar-10-batches-py",),
    "ijepa cifar100": ("cifar-100-python",),
    "vjepa kinetics": ("kinetics400/targz/*.tar.gz", "kinetics400/train.csv"),
    "lejepa imagenette": ("imagenette2-160",),
    "lewm pusht": ("**/pusht_expert_train.lance",),
    "lewm tworoom": ("**/tworoom.lance",),
}
KINETICS_VIDEOS = 24

# Exempt from `ambiguous`. The data fixes image_size and action_dimension, TwoRoom ships windows of 2 frames, and the
# CIFAR-10 run is too short for a second epoch, so kNN has to run on the first.
NEEDED = {
    "ijepa cifar10": {"eval.knn_every"},
    "lewm vicreg": {"views.num_frames"},
    "lewm pusht": {"model.image_size", "model.action_dimension"},
    "lewm tworoom": {"model.image_size", "model.action_dimension", "views.num_frames"},
    "vjepa2_ac shipped": {"model.image_size"},
    "vjepa2_ac smooth_l1": {"model.image_size"},
}

PREDICTORS = ("transformer", "transformer_rope", "causal_adaln", "block_causal")
# `train` refuses to change these unless the other key has one of the values listed.
USED_WITH = {
    **{
        f"model.predictor_{setting}": ("model.predictor", PREDICTORS)
        for setting in ("depth", "num_heads", "head_dimension", "mlp_dimension", "dropout", "output_hidden")
    },
    "model.projector_hidden": ("model.projector", ("mlp",)),
    "model.projector_dimension": ("model.projector", ("mlp",)),
    "optimization.ema": ("loss.target", ("ema",)),
    "loss.regularizer_input": ("loss.regularizer", ("sigreg", "vicreg")),
    "loss.regularizer_weight": ("loss.regularizer", ("sigreg", "vicreg")),
    "loss.sigreg_num_slices": ("loss.regularizer", ("sigreg",)),
}

# Overrides for one side, keyed by method or by run ("ijepa sigreg"). If you rename a config key, move its override here
# from JOBS or RUNS, old name under base and new name under branch. Move the new name back after the merge. A key that
# keeps its name but takes its value in another form, such as a list, is done the same way. A new key goes under
# branch, with the value that trains as the base does, until the base has it too, and then in JOBS or RUNS.
ONLY: dict[str, dict[str, str]] = {
    "base": {
        "lewm": "model.history_size=2 model.projector_hidden=36",
        "lewm vicreg": "model.history_size=1",
        "lewm pusht": "model.history_size=10",
        "lewm tworoom": "model.history_size=1",
    },
    "branch": {
        "lewm": "views.num_frames=3 model.projector_hidden=[36] model.projector_dimension=24",
        "lewm vicreg": "views.num_frames=2",
        "lewm pusht": "views.num_frames=11",
        "lewm tworoom": "views.num_frames=2",
    },
}

# Runs of settings their branch added. One is skipped while the base lacks a setting it overrides, where any other run
# fails. Once the base has them its name must go, or the script fails. ONLY does not apply to them.
NEW: set[str] = {"lewm stopgrad", "lewm no_projector"}

# Augmentations and phases run in the order the config lists them.
ORDERED = {"data.augmentations", "phases"}


def cases(methods: Iterable[str] = JOBS) -> list[tuple[str, str]]:
    return [(method, name) for method in methods for name in RUNS[method]]


def only(run: str, side: str) -> list[str]:
    """Returns what ONLY overrides for one side of a run."""

    return [] if run in NEW else " ".join(ONLY[side].get(key, "") for key in (run.split()[0], run)).split()


def matched(run: str) -> set[str]:
    """Returns the keys ONLY gives the branch a value for that the base has no key for, renamed ones left out."""

    old, new = ([override.partition("=") for override in only(run, side)] for side in ("base", "branch"))
    renamed = {value for _, _, value in old}
    return {key for key, _, value in new if value not in renamed}


def reshaped(method: str) -> set[str]:
    """Returns the keys ONLY gives each side of a method's runs another value for, as their form changed."""

    old, new = (dict(override.split("=", 1) for override in only(method, side)) for side in ("base", "branch"))
    return {key for key, value in old.items() if new.get(key, value) != value}


def arguments(method: str, name: str, side: str, data: object = None) -> list[str]:
    seed = f"run.seed={101 + cases().index((method, name))}"
    return [
        argument.replace("{data}", str(data))
        for argument in " ".join([JOBS[method], RUNS[method][name], seed, *only(f"{method} {name}", side)]).split()
    ]


def lacking(config: dict[str, Any], overrides: Iterable[str]) -> list[str]:
    """Returns the keys that overrides set and config does not have."""

    has = dict(settings(config))
    return [key for key in (override.partition("=")[0] for override in overrides) if key not in has]


def stale(names: Iterable[str], configs: dict[str, dict[str, Any]]) -> list[str]:
    """Returns those of names, taken from NEW, whose every setting configs has, so the base can train them."""

    found = []
    for run in sorted(names):
        method, name = run.split()
        shipped, *overrides = arguments(method, name, "base")
        if not lacking(configs[shipped], overrides):
            found.append(run)
    return found


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True).stdout.strip()


@contextlib.contextmanager
def checkout(ref: str, path: pathlib.Path) -> Iterator[None]:
    git("worktree", "add", "--quiet", "--detach", str(path), ref)
    try:
        yield
    finally:
        git("worktree", "remove", "--force", str(path))


def python(tree: pathlib.Path, path: pathlib.Path, code: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Runs code in a new process that imports the package from tree and works in the new directory path."""

    path.mkdir(parents=True)
    # PYTHONPATH wins over the installed package. One thread each, as the runs already fill the cores.
    env = {**os.environ, "PYTHONPATH": str(tree), "OMP_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, "-c", code, *args], cwd=path, env=env, capture_output=True, text=True)


def only_on_one_side(base: Set[str], branch: Set[str]) -> list[str]:
    return [
        f"only on the {side}: {', '.join(sorted(names))}"
        for side, names in (("base", base - branch), ("branch", branch - base))
        if names
    ]


def settings(config: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Yields (dotted key, value) for every value in config, and the list of names in each section of ORDERED."""

    for name, value in config.items():
        key = f"{prefix}{name}"
        if key in ORDERED:
            yield key, list(value)
        if isinstance(value, dict):
            yield from settings(value, f"{key}.")
        else:
            yield key, value


def numbers(config: dict[str, Any]) -> dict[str, float]:
    """Returns every number in config by its dotted key, and those in a list by key[index]."""

    found = {}
    for key, value in settings(config):
        items = [(f"{key}[{index}]", item) for index, item in enumerate(value)] if isinstance(value, list) else []
        found.update({name: item for name, item in items or [(key, value)] if type(item) in (int, float)})
    return found


def ambiguous(
    config: dict[str, Any],
    shipped: Iterable[dict[str, Any]],
    needed: Collection[str] = (),
    matched: Collection[str] = (),
) -> list[str]:
    """Returns a line for each number in config that code could misread and still train the same.

    Args:
        needed: keys whose value may ship.
        matched: keys left out, as only one value trains as the base does.
    """

    # Results don't depend on the number of workers.
    skipped = {"data.num_workers", *matched}
    found = {key: value for key, value in numbers(config).items() if key.partition("[")[0] not in skipped}
    chosen = dict(settings(config))
    unused = {key for key, (chooser, choices) in USED_WITH.items() if chosen.get(chooser, choices[0]) not in choices}
    lines = [
        f"{key} and {other} are both {value}"
        for (key, value), (other, same) in itertools.combinations(found.items(), 2)
        if value == same and not {key.partition("[")[0], other.partition("[")[0]} <= unused
    ]
    # A shipped value may also be a default in the code, and 0 or 1 often does nothing.
    ships = {pair for other in shipped for pair in numbers(other).items()}
    return lines + [
        f"{key} is {value}, which is 0, 1 or a value that ships"
        for key, value in found.items()
        if key.partition("[")[0] not in {*needed, *unused} and (value in (0, 1) or (key, value) in ships)
    ]


def compare_configs(base: dict[str, Any], branch: dict[str, Any]) -> tuple[bool, str, list[str]]:
    """Returns whether the settings both sides ship are equal, a summary, and a line per setting not compared.

    Those are the settings only one side has and the `reshaped` ones.
    """

    shared = sorted(base.keys() & branch.keys())
    old, new = (
        {f"{name} {key}": value for name in shared for key, value in settings(side[name])} for side in (base, branch)
    )
    changed = [
        found
        for name in shared
        for key in sorted(reshaped(str(base[name].get("variant"))))
        if (found := f"{name} {key}") in old and found in new
    ]
    both = [key for key in old if key in new and key not in changed]
    # repr, because True == 1 and NaN != NaN.
    differences = [
        f"{key} is {old[key]} on the base and {new[key]} on the branch"
        for key in both
        if repr(old[key]) != repr(new[key])
    ]
    if not both:
        differences.append("no setting in common")

    alone = (
        [
            f"only on the {side}: {name}"
            for side, names, others in (("base", base, branch), ("branch", branch, base))
            for name in names
            if name not in others
        ]
        + [
            f"only on the {side}: {key}, {value}"
            for side, values, others in (("base", old, new), ("branch", new, old))
            for key, value in values.items()
            if key not in others
        ]
        + [f"in another form: {key}, {old[key]} on the base and {new[key]} on the branch" for key in changed]
    )
    line = "; ".join(
        ["differs", *differences] if differences else [f"same, {len(both)} settings in {len(shared)} files"]
    )
    return not differences, line, alone


def read_metrics(path: pathlib.Path, ignore: list[str]) -> list[dict[str, Any]]:
    [file] = path.rglob("metrics.jsonl")
    # Keep NaN as a string so it equals itself.
    lines = [json.loads(line, parse_constant=str) for line in file.read_text().splitlines()]
    lines = [
        {key: value for key, value in line.items() if not any(fnmatch.fnmatchcase(key, glob) for glob in ignore)}
        for line in lines
    ]
    # Drop lines left with no metric, or they would shift the ones after them.
    return [line for line in lines if line.keys() - set(POSITION)]


def compare_metrics(base: list[dict[str, Any]], branch: list[dict[str, Any]]) -> str | None:
    """Returns the metrics only one side logs, else the first value that differs, else None."""

    base_keys, branch_keys = ({key for line in lines for key in line} for lines in (base, branch))
    if base_keys != branch_keys:
        return "; ".join(only_on_one_side(base_keys, branch_keys))
    if not base:
        return "no metric to compare"

    no_line: dict[str, Any] = {}
    for old, new in itertools.zip_longest(base, branch, fillvalue=no_line):
        for key in (*old, *new):
            before, after = old.get(key, "nothing"), new.get(key, "nothing")
            if before != after:
                line = old or new
                where = " ".join(f"{name} {line[name]}" for name in POSITION if name in line)
                return f"{where}: {key} is {before} on the base and {after} on the branch"
    return None


def tensors(state: Any, name: tuple[Any, ...] = ()) -> Iterator[tuple[tuple[Any, ...], torch.Tensor]]:
    """Yields (path of keys, tensor) for each tensor in state outside the optimizer."""

    if isinstance(state, torch.Tensor):
        yield name, state
    elif isinstance(state, dict):
        for key, value in state.items():
            if key != "optimizer":
                yield from tensors(value, (*name, key))
    elif isinstance(state, list | tuple):
        for index, value in enumerate(state):
            yield from tensors(value, (*name, index))


def read_weights(path: pathlib.Path) -> dict[tuple[Any, ...], Weight]:
    return {
        name: (tensor.dtype, tensor.shape, tensor.flatten().contiguous().view(torch.uint8).numpy().tobytes())
        for file in path.rglob("ckpt*.pt")
        for name, tensor in tensors(torch.load(file, map_location="cpu"), file.relative_to(path).parts)
    }


def compare_weights(base: dict[tuple[Any, ...], Weight], branch: dict[tuple[Any, ...], Weight]) -> tuple[bool, str]:
    """Compares weights by name, or by value alone if the names differ, so that a rename passes."""

    if not base:
        return False, "the base saved no weights"
    if base.keys() == branch.keys():
        different = [name for name in base if base[name] != branch[name]]
        if different:
            first = " ".join(map(str, different[0]))
            return False, f"{len(different)} of {len(base)} tensors differ, compared by name, the first {first}"
        return True, f"{len(base)} tensors by name"

    base_values, branch_values = collections.Counter(base.values()), collections.Counter(branch.values())
    gone, new = (base_values - branch_values).total(), (branch_values - base_values).total()
    if gone or new:
        return False, (
            f"{gone} of {len(base)} tensors on the base and {new} of {len(branch)} on the branch have no match, "
            "compared by value as their names differ"
        )
    return True, f"{len(base)} tensors by value as their names differ"


def compare_runs(base: pathlib.Path, branch: pathlib.Path, ignore: list[str]) -> tuple[bool, str]:
    metrics = read_metrics(base, ignore)
    difference = compare_metrics(metrics, read_metrics(branch, ignore))
    same, weights = compare_weights(read_weights(base), read_weights(branch))
    if difference is None and same:
        return True, f"same, {len(metrics)} lines and {weights}"
    return False, "; ".join(["differs", *([difference] if difference else []), *([] if same else [weights])])


def sample_kinetics(part: pathlib.Path, path: pathlib.Path) -> None:
    """Makes path a small Kinetics-400 folder from the first videos in part."""

    (path / "targz").mkdir(parents=True)
    (path / "train.csv").symlink_to(part.parents[1] / "train.csv")
    with tarfile.open(part) as videos, tarfile.open(path / "targz" / part.name, "w:gz", compresslevel=1) as sample:
        for video in itertools.islice((member for member in videos if member.isfile()), KINETICS_VIDEOS):
            sample.addfile(video, videos.extractfile(video))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main", help="the commit to compare with (default: %(default)s)")
    parser.add_argument("--methods", nargs="+", choices=JOBS, default=list(JOBS), help="the methods to train")
    parser.add_argument(
        "--ignore", nargs="+", default=[], metavar="GLOB", help="metrics to leave out, e.g. one only the branch logs"
    )
    parser.add_argument(
        "--data",
        type=pathlib.Path,
        default=ROOT / "data",
        metavar="DIR",
        help="the folder of real datasets; a run whose dataset is not in it is skipped (default: %(default)s)",
    )
    args = parser.parse_args()
    try:
        commit = git("rev-parse", "--verify", "--quiet", "--short", f"{args.base}^{{commit}}")
    except subprocess.CalledProcessError:
        parser.error(f"--base is {args.base}, which is not a commit here.")

    folder = args.data.resolve()
    failed: list[str] = []
    skipped: list[str] = []
    untrained: list[str] = []
    with tempfile.TemporaryDirectory(prefix="identity-") as directory:
        temporary = pathlib.Path(directory).resolve()
        trees = {"base": temporary / "tree", "branch": ROOT}
        names = {"base": f"{args.base} at {commit}", "branch": "the working tree"}
        with checkout(commit, trees["base"]), concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:

            def stop(*_: object) -> None:
                pool.shutdown(wait=False, cancel_futures=True)
                sys.exit("Stopped.")

            # Otherwise SIGTERM leaves the worktree behind.
            signal.signal(signal.SIGTERM, stop)

            configs = {}
            for side, tree in trees.items():
                code = "import jepa_playground; print(jepa_playground.__file__)"
                imported = python(tree, temporary / side / "import", code).stdout.strip()
                if imported != str(tree / "jepa_playground" / "__init__.py"):
                    sys.exit(f"The {side} should import the package from {tree}, but imports {imported or 'nothing'}.")
                print(f"{side:<20} {names[side]}, {imported}")
                loaded = python(tree, temporary / side / "configs", LOAD_CONFIGS)
                if loaded.returncode:
                    sys.exit(f"The {side} cannot load the configs it ships.\n{loaded.stderr}")
                configs[side] = json.loads(loaded.stdout)

            same, line, alone = compare_configs(configs["base"], configs["branch"])
            if not same:
                failed.append("configs")
            print(f"{'configs':<20} {line}", flush=True)

            listed = stale(NEW, configs["base"])
            if listed:
                failed.append("NEW")
                print(f"{'NEW':<20} lists runs the base can train, so take them out: {', '.join(listed)}", flush=True)

            runs = {}
            for method, name in cases(args.methods):
                run = f"{method} {name}"
                shipped, *overrides = arguments(method, name, "base")
                new = lacking(configs["base"][shipped], overrides) if run in NEW else []
                if new:
                    untrained.append(run)
                    print(f"{run:<20} SKIPPED, the base has no {', '.join(new)}", flush=True)
                    continue
                found = {pattern: min(folder.glob(pattern), default=None) for pattern in DATA.get(run, ())}
                missing = [pattern for pattern, match in found.items() if match is None]
                if missing:
                    skipped.append(run)
                    print(f"{run:<20} SKIPPED, there is no {' or '.join(missing)} in {folder}", flush=True)
                    continue
                for side, tree in trees.items():
                    data = next(iter(found.values()), None)
                    if run == "vjepa kinetics" and data is not None:
                        # Decoded frames are cached beside the videos, so each side needs its own copy.
                        part, data = data, temporary / side / "kinetics"
                        sample_kinetics(part, data)
                    code = "from jepa_playground.cli import main; main()"
                    path = temporary / side / method / name
                    runs[run, side] = pool.submit(
                        python, tree, path, code, "train", *arguments(method, name, side, data)
                    )

            for method, name in cases(args.methods):
                run = f"{method} {name}"
                if run in (*skipped, *untrained):
                    continue
                results = {side: runs[run, side].result() for side in trees}
                errors = {side: result.stderr for side, result in results.items() if result.returncode}
                if errors:
                    same, line = False, f"did not train on the {' or the '.join(errors)}"
                    print(*errors.values(), sep="\n", file=sys.stderr)
                else:
                    base, branch = (temporary / side / method / name for side in trees)
                    same, line = compare_runs(base, branch, args.ignore)
                    [trained] = branch.rglob("config.yaml")
                    unclear = ambiguous(
                        yaml.safe_load(trained.read_text()),
                        configs["branch"].values(),
                        NEEDED.get(run, ()),
                        matched(run),
                    )
                    if unclear:
                        same, line = False, f"{line}, but could have missed a change: {'; '.join(unclear)}"
                if not same:
                    failed.append(run)
                print(f"{run:<20} {line}", flush=True)

    print()
    print(f"FAILED: {', '.join(failed)}." if failed else f"All {len(runs) // 2} runs are the same.")
    if skipped:
        print(f"SKIPPED {len(skipped)} runs, so nothing checked the code that reads their data: {', '.join(skipped)}.")
    if untrained:
        print(f"SKIPPED {len(untrained)} runs the base cannot train, so nothing checked them: {', '.join(untrained)}.")
    if alone:
        print("NOT COMPARED, as one side lacks them or has them in another form. Check that its code does what the")
        print("value on the other side says:")
        print(*(f"    {name}" for name in alone), sep="\n")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
