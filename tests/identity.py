"""Trains each method on a base commit and on the working tree, and checks both log the same metrics and weights."""

import argparse
import collections
import concurrent.futures
import contextlib
import fnmatch
import itertools
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from typing import Any

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]

COMMON = "runtime.device=cpu logging.log_every=1"
FAKE_DATA = "data.fake_data=true data.num_workers=0"
PROBES = "eval.online_probe=true eval.knn_every=1"
VIT = "model.embedding_dimension=24 model.depth=1 model.num_heads=2"
PREDICTOR = "model.predictor_dimension=24 model.predictor_depth=1"

# The arguments each method is trained with: its shipped config, shrunk to two epochs of a few steps on made-up data.
# The warmup is lengthened where the shipped share of so short a run rounds to no step.
JOBS = {
    "ijepa": f"""ijepa/cifar10_IJEPA {COMMON} {FAKE_DATA} {PROBES} {VIT} {PREDICTOR}
        data.batch_size=64 optimization.epochs=2""",
    "vjepa": f"""vjepa/kinetics400_VJEPA {COMMON} {FAKE_DATA} {PROBES} {VIT} {PREDICTOR}
        data.batch_size=4 model.num_frames=4 optimization.epochs=2""",
    "vjepa2": f"""vjepa2/kinetics400_VJEPA2 {COMMON} {FAKE_DATA} {PROBES} {VIT} {PREDICTOR}
        phases.pretrain.num_frames=4 phases.pretrain.batch_size=4 phases.pretrain.epochs=2
        phases.cooldown.num_frames=8 phases.cooldown.batch_size=4 phases.cooldown.epochs=2""",
    "lejepa": f"""lejepa/cifar10_LeJEPA {COMMON} {FAKE_DATA} {PROBES} {VIT}
        data.batch_size=64 model.head_dimension=24 model.projector_hidden=32
        optimization.epochs=2 optimization.warmup_fraction=0.2""",
    "lewm": f"""lewm/pusht_LeWM {COMMON} {FAKE_DATA} {VIT}
        data.batch_size=8 data.test_fraction=0.5 model.image_size=28 model.projector_hidden=32
        model.predictor_depth=1 model.predictor_heads=2 model.predictor_head_dimension=8
        model.predictor_mlp_dimension=32 optimization.epochs=2 optimization.warmup_fraction=0.2""",
    "vjepa2_ac": f"""vjepa2/toy_VJEPA2_AC {COMMON} {VIT} {PREDICTOR} encoder_checkpoint=null
        data.num_episodes=10 data.num_frames=4 data.batch_size=2
        optimization.epochs=2 optimization.warmup_fraction=0.2 optimization.decay_fraction=0.2""",
}

# Overrides for one side only, by method. A branch that renames a config key takes its override out of JOBS, and puts
# the old name in the base's and the new one in the branch's. After the merge the new name goes back into JOBS.
ONLY: dict[str, dict[str, str]] = {"base": {}, "branch": {}}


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


def read_metrics(path: pathlib.Path, ignore: list[str]) -> list[dict[str, Any]]:
    """Returns the lines of the metrics.jsonl under path, without the metrics a glob in ignore matches."""

    [file] = path.rglob("metrics.jsonl")
    # NaN is read as a string, so that it equals itself.
    lines = [json.loads(line, parse_constant=str) for line in file.read_text().splitlines()]
    return [
        {key: value for key, value in line.items() if not any(fnmatch.fnmatchcase(key, glob) for glob in ignore)}
        for line in lines
    ]


def compare_metrics(base: list[dict[str, Any]], branch: list[dict[str, Any]]) -> tuple[str | None, list[str]]:
    """Compares the metrics both sides log, line by line.

    Returns:
        (the first difference, or None, and a note for each side that logs metrics the other does not).
    """

    base_keys, branch_keys = ({key for line in lines for key in line} for lines in (base, branch))
    notes = [
        f"only on the {side}: {', '.join(sorted(keys))}"
        for side, keys in (("base", base_keys - branch_keys), ("branch", branch_keys - base_keys))
        if keys
    ]
    position = {"phase", "epoch", "step"}
    shared = base_keys & branch_keys
    if not shared - position:
        return "no metric in common", notes

    # A line of metrics that only one side logs is left out, or it would shift every line after it.
    base, branch = (
        [
            {key: value for key, value in line.items() if key in shared}
            for line in lines
            if line.keys() & shared - position
        ]
        for lines in (base, branch)
    )
    no_line: dict[str, Any] = {}
    for old, new in itertools.zip_longest(base, branch, fillvalue=no_line):
        for key in (*old, *new):
            before, after = old.get(key, "nothing"), new.get(key, "nothing")
            if before != after:
                line = old or new
                where = " ".join(f"{name} {line[name]}" for name in ("phase", "epoch", "step") if name in line)
                return f"{where}: {key} is {before} on the base and {after} on the branch", notes
    return None, notes


def tensors(state: Any) -> Iterator[torch.Tensor]:
    """Yields every tensor nested in state, leaving out what is under a key named optimizer."""

    if isinstance(state, torch.Tensor):
        yield state
    elif isinstance(state, dict):
        for key, value in state.items():
            if key != "optimizer":
                yield from tensors(value)
    elif isinstance(state, list | tuple):
        for value in state:
            yield from tensors(value)


def read_weights(path: pathlib.Path) -> collections.Counter[tuple[torch.dtype, torch.Size, bytes]]:
    """Counts each distinct (dtype, shape, bytes) among the weights of the checkpoints under path."""

    return collections.Counter(
        (tensor.dtype, tensor.shape, tensor.flatten().contiguous().view(torch.uint8).numpy().tobytes())
        for file in path.rglob("ckpt*.pt")
        for tensor in tensors(torch.load(file, map_location="cpu"))
    )


def compare(base: pathlib.Path, branch: pathlib.Path, ignore: list[str]) -> tuple[bool, str]:
    """Returns whether the runs under base and branch hold the same numbers, and one line saying so or how not."""

    metrics = read_metrics(base, ignore)
    difference, notes = compare_metrics(metrics, read_metrics(branch, ignore))
    differences = [] if difference is None else [difference]

    base_weights, branch_weights = read_weights(base), read_weights(branch)
    gone, new = (base_weights - branch_weights).total(), (branch_weights - base_weights).total()
    if gone or new:
        differences.append(
            f"{gone} of {base_weights.total()} tensors on the base and {new} of {branch_weights.total()} on the branch "
            "have no match"
        )
    if not base_weights:
        differences.append("the base saved no weights")

    if differences:
        return False, "; ".join(["differs", *differences, *notes])
    return True, "; ".join([f"same, {len(metrics)} lines and {base_weights.total()} tensors", *notes])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main", help="the commit to compare with (default: %(default)s)")
    parser.add_argument("--methods", nargs="+", choices=JOBS, default=list(JOBS), help="the methods to train")
    parser.add_argument("--ignore", nargs="+", default=[], metavar="GLOB", help="metrics to leave out, e.g. 'emb_*'")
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
            for side, tree in trees.items():
                code = "import jepa_playground; print(jepa_playground.__file__)"
                imported = python(tree, temporary / side / "import", code).stdout.strip()
                if imported != str(tree / "jepa_playground" / "__init__.py"):
                    sys.exit(f"The {side} should import the package from {tree}, but imports {imported or 'nothing'}.")
                print(f"{side:<10} {names[side]}, {imported}")

            code = "from jepa_playground.cli import main; main()"
            runs = {
                (method, side): pool.submit(
                    python,
                    tree,
                    temporary / side / method,
                    code,
                    "train",
                    *JOBS[method].split(),
                    *ONLY[side].get(method, "").split(),
                )
                for method in args.methods
                for side, tree in trees.items()
            }
            for method in args.methods:
                errors = {side: result.stderr for side in trees if (result := runs[method, side].result()).returncode}
                if errors:
                    same, line = False, f"did not train on the {' or the '.join(errors)}"
                    print(*errors.values(), sep="\n", file=sys.stderr)
                else:
                    same, line = compare(temporary / "base" / method, temporary / "branch" / method, args.ignore)
                failed |= not same
                print(f"{method:<10} {line}", flush=True)
    sys.exit(failed)


if __name__ == "__main__":
    main()
