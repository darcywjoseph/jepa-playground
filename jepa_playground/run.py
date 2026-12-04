"""One directory per training run: its config, metadata, metrics, checkpoints and result files."""

import json
import os
import pathlib
import platform
import random
import subprocess
import sys
import zlib
from datetime import UTC, datetime
from typing import Any

import numpy as np
import torch
import yaml

from jepa_playground import runtime

PACKAGE_DIR = pathlib.Path(__file__).parent
SCHEMA = "jepa.result/v1"
# a different data.num_workers would change the random streams, so it is not here.
RESUME_MAY_CHANGE = {"run.resume", "run.dir", "data.data_dir", "logging.log_every"}


def run_dir(config: dict[str, Any]) -> pathlib.Path:
    """Returns `<run.dir>/<run.name>`."""

    return pathlib.Path(config["run"]["dir"]) / config["run"]["name"]


def seed_everything(seed: int) -> None:
    """Seeds Python `random`, NumPy and torch."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_epoch(seed: int, epoch: int, phase: str = "") -> None:
    """Seeds as `seed_everything` does, from the run seed, the phase and the epoch."""

    seed_everything(zlib.crc32(f"{seed}/{phase}/{epoch}".encode()))


def git_state(directory: pathlib.Path = PACKAGE_DIR) -> tuple[str | None, bool | None]:
    """Returns (HEAD commit, whether the work tree has changes) for the repo holding directory, or (None, None)."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=directory, capture_output=True, text=True, check=True).stdout

    try:
        return git("rev-parse", "HEAD").strip(), bool(git("status", "--porcelain").strip())
    except (OSError, subprocess.CalledProcessError):
        return None, None


def run_metadata(device: torch.device, settings: runtime.Settings | None = None) -> dict[str, Any]:
    """Returns where and how a run started: git state, command line, versions, device, speed settings, UTC time."""

    commit, dirty = git_state()
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "argv": list(sys.argv),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": device.type,
        "device_name": runtime.device_name(device),
        "runtime": None if settings is None else settings._asdict(),
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def check_resume(config: dict[str, Any]) -> bool:
    """Returns whether `run.resume` continues a run that has saved a checkpoint.

    Raises:
        ValueError: if it does and the config differs from the run's outside RESUME_MAY_CHANGE.
    """

    path = run_dir(config)
    if not (config["run"]["resume"] and any(path.glob("ckpt*.pt"))):
        return False

    saved = yaml.safe_load((path / "config.yaml").read_text())
    key = _first_difference(config, saved)
    if key is not None:
        raise ValueError(f"run.resume=true needs the config {path} started with, but {key} differs from it.")
    return True


def _first_difference(config: dict[str, Any], saved: dict[str, Any], prefix: str = "") -> str | None:
    """Returns the first dotted key outside RESUME_MAY_CHANGE whose value differs, or None."""

    for name in [*config, *(name for name in saved if name not in config)]:
        key, value, saved_value = prefix + name, config.get(name), saved.get(name)
        if isinstance(value, dict) and isinstance(saved_value, dict):
            found = _first_difference(value, saved_value, f"{key}.")
            if found is not None:
                return found
        elif value != saved_value and key not in RESUME_MAY_CHANGE:
            return key
    return None


def start_run(config: dict[str, Any], device: torch.device, settings: runtime.Settings | None = None) -> pathlib.Path:
    """Starts or, with `run.resume=true`, continues the run directory, then seeds from `run.seed`.

    Returns:
        The run directory. A new run writes `config.yaml` and `meta.json`. A resume adds to "resumes" in `meta.json`
        and drops the `metrics.jsonl` records that no checkpoint covers.
    Raises:
        FileExistsError: if the directory already holds a run and `run.resume` is false.
        ValueError: if resuming with a config that differs from the run's, see `check_resume`.
    """

    path = run_dir(config)
    if not config["run"]["resume"] and (path / "config.yaml").exists():
        raise FileExistsError(
            f"{path} already holds a run. Pick another name, e.g. run.name=<other>, or resume it with run.resume=true."
        )

    if check_resume(config):
        meta = json.loads((path / "meta.json").read_text())
        meta.setdefault("resumes", []).append(run_metadata(device, settings))
        (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        _drop_uncovered_metrics(path)
    else:
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        (path / "meta.json").write_text(json.dumps(run_metadata(device, settings), indent=2) + "\n")
        (path / "metrics.jsonl").unlink(missing_ok=True)

    seed_everything(config["run"]["seed"])
    return path


def _drop_uncovered_metrics(path: pathlib.Path) -> None:
    """Drops each record whose step is not before the "step" of a checkpoint with the record's "phase"."""

    covered: dict[str | None, int] = {}
    for file in path.glob("ckpt*.pt"):  # not the features-*.pt caches
        state = torch.load(file, map_location="cpu", mmap=True)
        covered[state.get("phase")] = max(state["step"], covered.get(state.get("phase"), 0))

    metrics = path / "metrics.jsonl"
    if metrics.exists():
        records = [json.loads(line) for line in metrics.read_text().splitlines()]
        kept = [record for record in records if record["step"] < covered.get(record.get("phase"), 0)]
        metrics.write_text("".join(json.dumps(record) + "\n" for record in kept))


def load_checkpoint(path: pathlib.Path, name: str = "ckpt.pt") -> dict[str, Any] | None:
    """Returns the checkpoint `path / name` with its tensors on the CPU, or None if there is none."""

    file = path / name
    if not file.exists():
        return None
    state = torch.load(file, map_location="cpu")
    print(f"resuming {file} after epoch {state['epoch']}, at step {state['step']}")
    return state


def save_checkpoint(path: pathlib.Path, state: dict[str, Any], name: str = "ckpt.pt") -> None:
    """Saves state, which must hold "epoch" and "step" (the next step), as `path / name`.

    Args:
        state: may also hold "phase"; a resume keeps only the metrics records of that phase before "step".
    """

    file = path / name
    partial = file.with_suffix(".pt.partial")
    torch.save(state, partial)
    os.replace(partial, file)  # a crash mid-save leaves the previous checkpoint whole


def log(path: pathlib.Path, record: dict[str, Any]) -> None:
    """Appends record as one JSON line to `path / "metrics.jsonl"`."""

    with open(path / "metrics.jsonl", "a") as file:
        file.write(json.dumps(record) + "\n")


def write_result(result: dict[str, Any], path: pathlib.Path) -> None:
    """Writes result as indented JSON with a trailing newline, creating parent directories."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
