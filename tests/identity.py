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
import tempfile
from collections.abc import Iterator, Set
from typing import Any

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]

Weight = tuple[torch.dtype, torch.Size, bytes]

# What says where in a run a line of metrics was logged.
POSITION = ("phase", "epoch", "step")

LOAD_CONFIGS = """
import json
from jepa_playground.config import config_files, load_config
print(json.dumps({name: load_config(name) for name in config_files()}))
"""

COMMON = "runtime.device=cpu logging.log_every=1"
FAKE_DATA = "data.fake_data=true"
PROBES = "eval.online_probe=true eval.knn_every=1"
VIT = "model.embedding_dimension=24 model.depth=3 model.num_heads=2"
PREDICTOR = "model.predictor_dimension=24 model.predictor_depth=3"
# At least three steps of warmup, so that the shape of the ramp shows, and at least as many after it.
SCHEDULE = "optimization.epochs=2 optimization.warmup_fraction=0.4"

# The arguments each method is trained with: its shipped config, shrunk to two epochs of a few steps on made-up data.
# A method that ships with data workers has two.
JOBS = {
    "ijepa": f"""ijepa/cifar10_IJEPA {COMMON} {FAKE_DATA} {PROBES} {VIT} {PREDICTOR} {SCHEDULE}
        data.batch_size=64 data.num_workers=2""",
    "vjepa": f"""vjepa/kinetics400_VJEPA {COMMON} {FAKE_DATA} {PROBES} {VIT} {PREDICTOR} {SCHEDULE}
        data.batch_size=4 model.num_frames=4""",
    "vjepa2": f"""vjepa2/kinetics400_VJEPA2 {COMMON} {FAKE_DATA} {PROBES} {VIT} {PREDICTOR}
        phases.pretrain.num_frames=4 phases.pretrain.batch_size=4 phases.pretrain.epochs=2
        phases.pretrain.warmup_fraction=0.4
        phases.cooldown.num_frames=8 phases.cooldown.batch_size=4 phases.cooldown.epochs=2""",
    "lejepa": f"""lejepa/cifar10_LeJEPA {COMMON} {FAKE_DATA} {PROBES} {VIT} {SCHEDULE}
        data.batch_size=64 data.num_workers=2 model.head_dimension=24 model.projector_hidden=32""",
    "lewm": f"""lewm/pusht_LeWM {COMMON} {FAKE_DATA} {VIT} {SCHEDULE}
        data.batch_size=8 data.num_workers=2 data.test_fraction=0.5 model.image_size=28 model.projector_hidden=32
        model.predictor_depth=3 model.predictor_heads=2 model.predictor_head_dimension=8
        model.predictor_mlp_dimension=32""",
    "vjepa2_ac": f"""vjepa2/toy_VJEPA2_AC {COMMON} {VIT} {PREDICTOR} {SCHEDULE} encoder_checkpoint=null
        data.num_episodes=10 data.num_frames=4 data.batch_size=2 optimization.decay_fraction=0.4""",
}

# Further runs of a method, by the arguments they add: parts and settings its run above does not use. They load their
# data without workers, since macOS waits five seconds for each worker to stop.
NO_WORKERS = "data.num_workers=0"
MORE = {
    "ijepa": {
        "sigreg": f"{NO_WORKERS} loss.regularizer=sigreg loss.target=stopgrad loss.prediction=mse",
        "vicreg": f"{NO_WORKERS} loss.regularizer=vicreg loss.target=none",
        # A context this small often has to be drawn again.
        "masks": f"{NO_WORKERS} mask.min_keep=20 mask.context_scale=[0.4,0.6]",
    },
    "vjepa": {
        "sigreg": "loss.regularizer=sigreg loss.target=none loss.prediction=mse",
        "vicreg": "loss.regularizer=vicreg loss.target=stopgrad",
        "masks": "mask.min_keep=24",
    },
    "vjepa2": {
        "sigreg": "loss.regularizer=sigreg loss.target=stopgrad",
        "vicreg": "loss.regularizer=vicreg loss.target=none phases.cooldown.max_steps=5",
    },
    "lejepa": {
        "vicreg": f"{NO_WORKERS} loss.regularizer=vicreg model.class_token=false model.learned_positions=false",
        "none": f"{NO_WORKERS} loss.regularizer=none optimization.max_steps=11",
    },
    "lewm": {
        "vicreg": f"{NO_WORKERS} loss.regularizer=vicreg model.history_size=1",
        "none": f"{NO_WORKERS} loss.regularizer=none optimization.grad_clip=null",
    },
    "vjepa2_ac": {"rollout": "loss.auto_steps=3 loss.prediction=smooth_l1"},
}

# Overrides for one side only, by method for all its runs or by one run, such as "ijepa sigreg". A branch that renames a
# config key takes its override out of JOBS or MORE, and puts the old name in the base's and the new one in the
# branch's. After the merge the new name goes back.
ONLY: dict[str, dict[str, str]] = {"base": {}, "branch": {}}

# The config sections whose order counts: augmentations are applied, and phases trained, one after the other.
ORDERED = {"data.augmentations", "phases"}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True).stdout.strip()


@contextlib.contextmanager
def checkout(ref: str, path: pathlib.Path) -> Iterator[None]:
    """Holds ref checked out as a git worktree at path while open."""

    git("worktree", "add", "--quiet", "--detach", str(path), ref)
    try:
        yield
    finally:
        git("worktree", "remove", "--force", str(path))


def python(tree: pathlib.Path, path: pathlib.Path, code: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Runs code in a new process that imports the package from tree and works in the new directory path."""

    path.mkdir(parents=True)
    # PYTHONPATH comes before the copy of the package installed in the environment. The runs share the cores, so each
    # has one thread.
    env = {**os.environ, "PYTHONPATH": str(tree), "OMP_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, "-c", code, *args], cwd=path, env=env, capture_output=True, text=True)


def only_on_one_side(base: Set[str], branch: Set[str]) -> list[str]:
    """Returns a line for each side that has names the other does not."""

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


def compare_configs(base: dict[str, Any], branch: dict[str, Any]) -> tuple[bool, str]:
    """Returns whether every setting that both sides ship has one value, and one line saying so or which differ.

    Args:
        base, branch: each shipped config by its name.
    """

    shared = sorted(base.keys() & branch.keys())
    old, new = (
        {f"{name} {key}": value for name in shared for key, value in settings(side[name])} for side in (base, branch)
    )
    both = [key for key in old if key in new]
    # Compared as text, since True equals 1 and NaN does not equal itself.
    differences = [
        f"{key} is {old[key]} on the base and {new[key]} on the branch"
        for key in both
        if repr(old[key]) != repr(new[key])
    ]
    if not both:
        differences.append("no setting in common")

    notes = only_on_one_side(base.keys() | old.keys(), branch.keys() | new.keys())
    result = ["differs", *differences] if differences else [f"same, {len(both)} settings in {len(shared)} files"]
    return not differences, "; ".join([*result, *notes])


def read_metrics(path: pathlib.Path, ignore: list[str]) -> list[dict[str, Any]]:
    """Returns the lines of the metrics.jsonl under path, without the metrics a glob in ignore matches."""

    [file] = path.rglob("metrics.jsonl")
    # NaN is read as a string, so that it equals itself.
    lines = [json.loads(line, parse_constant=str) for line in file.read_text().splitlines()]
    lines = [
        {key: value for key, value in line.items() if not any(fnmatch.fnmatchcase(key, glob) for glob in ignore)}
        for line in lines
    ]
    # A line left with no metric goes too, or it would shift every line after it.
    return [line for line in lines if line.keys() - set(POSITION)]


def compare_metrics(base: list[dict[str, Any]], branch: list[dict[str, Any]]) -> str | None:
    """Returns the metrics only one side logs, or else the first value that differs, or None if all are equal."""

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
    """Yields (the keys that lead to it, tensor) for each tensor in state, except under a key named optimizer."""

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
    """Returns the weights in the checkpoints under path, by checkpoint file and name."""

    return {
        name: (tensor.dtype, tensor.shape, tensor.flatten().contiguous().view(torch.uint8).numpy().tobytes())
        for file in path.rglob("ckpt*.pt")
        for name, tensor in tensors(torch.load(file, map_location="cpu"), file.relative_to(path).parts)
    }


def compare_weights(base: dict[tuple[Any, ...], Weight], branch: dict[tuple[Any, ...], Weight]) -> tuple[bool, str]:
    """Returns whether both sides hold the same weights, and how they were compared or how they differ.

    They are compared by name if both sides have the same names. If not, a weight may have any name on the other side.
    """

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
    """Returns whether the runs under base and branch hold the same numbers, and one line saying so or how not."""

    metrics = read_metrics(base, ignore)
    difference = compare_metrics(metrics, read_metrics(branch, ignore))
    same, weights = compare_weights(read_weights(base), read_weights(branch))
    if difference is None and same:
        return True, f"same, {len(metrics)} lines and {weights}"
    return False, "; ".join(["differs", *([difference] if difference else []), *([] if same else [weights])])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main", help="the commit to compare with (default: %(default)s)")
    parser.add_argument("--methods", nargs="+", choices=JOBS, default=list(JOBS), help="the methods to train")
    parser.add_argument(
        "--ignore", nargs="+", default=[], metavar="GLOB", help="metrics to leave out, e.g. one only the branch logs"
    )
    args = parser.parse_args()
    try:
        commit = git("rev-parse", "--verify", "--quiet", "--short", f"{args.base}^{{commit}}")
    except subprocess.CalledProcessError:
        parser.error(f"--base is {args.base}, which is not a commit here.")

    failed = False
    with tempfile.TemporaryDirectory(prefix="identity-") as directory:
        temporary = pathlib.Path(directory).resolve()
        trees = {"base": temporary / "tree", "branch": ROOT}
        names = {"base": f"{args.base} at {commit}", "branch": "the working tree"}
        with checkout(commit, trees["base"]), concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:

            def stop(*_: object) -> None:
                pool.shutdown(wait=False, cancel_futures=True)
                sys.exit("Stopped.")

            # Without a handler, a SIGTERM would leave the worktree behind.
            signal.signal(signal.SIGTERM, stop)

            configs = {}
            for side, tree in trees.items():
                code = "import jepa_playground; print(jepa_playground.__file__)"
                imported = python(tree, temporary / side / "import", code).stdout.strip()
                if imported != str(tree / "jepa_playground" / "__init__.py"):
                    sys.exit(f"The {side} should import the package from {tree}, but imports {imported or 'nothing'}.")
                print(f"{side:<18} {names[side]}, {imported}")
                loaded = python(tree, temporary / side / "configs", LOAD_CONFIGS)
                if loaded.returncode:
                    sys.exit(f"The {side} cannot load the configs it ships.\n{loaded.stderr}")
                configs[side] = json.loads(loaded.stdout)

            same, line = compare_configs(configs["base"], configs["branch"])
            failed |= not same
            print(f"{'configs':<18} {line}", flush=True)

            code = "from jepa_playground.cli import main; main()"
            cases = [(method, "shipped", "") for method in args.methods]
            cases += [(method, *case) for method in args.methods for case in MORE[method].items()]
            runs = {}
            for method, name, more in cases:
                for side, tree in trees.items():
                    only = (ONLY[side].get(key, "") for key in (method, f"{method} {name}"))
                    train = ("train", *" ".join([JOBS[method], more, *only]).split())
                    runs[method, name, side] = pool.submit(python, tree, temporary / side / method / name, code, *train)
            for method, name, _ in cases:
                results = {side: runs[method, name, side].result() for side in trees}
                errors = {side: result.stderr for side, result in results.items() if result.returncode}
                if errors:
                    same, line = False, f"did not train on the {' or the '.join(errors)}"
                    print(*errors.values(), sep="\n", file=sys.stderr)
                else:
                    base, branch = (temporary / side / method / name for side in trees)
                    same, line = compare_runs(base, branch, args.ignore)
                failed |= not same
                print(f"{f'{method} {name}':<18} {line}", flush=True)
    sys.exit(failed)


if __name__ == "__main__":
    main()
