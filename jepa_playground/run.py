"""One directory per training run: its config, metadata, metrics and checkpoint.

Usage:
    path = start_run(config, device)
    log(path, {"step": 0, "loss": 1.5})
"""

import json
import pathlib
import platform
import random
import subprocess
import sys
from datetime import UTC, datetime
from typing import Any

import numpy as np
import torch
import yaml

from jepa_playground import runtime

PACKAGE_DIR = pathlib.Path(__file__).parent


def run_dir(config: dict[str, Any]) -> pathlib.Path:
    """Returns `<run.dir>/<run.name>`."""

    return pathlib.Path(config["run"]["dir"]) / config["run"]["name"]


def seed_everything(seed: int) -> None:
    """Seeds Python `random`, NumPy and torch."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_state(directory: pathlib.Path = PACKAGE_DIR) -> tuple[str | None, bool | None]:
    """Returns (HEAD commit, whether the work tree has changes) for the repo holding directory, or (None, None)."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=directory, capture_output=True, text=True, check=True).stdout

    try:
        return git("rev-parse", "HEAD").strip(), bool(git("status", "--porcelain").strip())
    except (OSError, subprocess.CalledProcessError):
        return None, None


def run_metadata(device: torch.device) -> dict[str, Any]:
    """Returns where and how a run started: git state, command line, versions, device and UTC start time."""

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
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def start_run(config: dict[str, Any], device: torch.device) -> pathlib.Path:
    """Creates the run directory, writes `config.yaml` and `meta.json`, and seeds from `run.seed`.

    Returns:
        The run directory.
    Raises:
        FileExistsError: if the directory already holds a run.
    """

    path = run_dir(config)
    if (path / "config.yaml").exists():
        raise FileExistsError(f"{path} already holds a run. Pick another name, e.g. run.name=<other>.")

    path.mkdir(parents=True, exist_ok=True)
    (path / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (path / "meta.json").write_text(json.dumps(run_metadata(device), indent=2) + "\n")
    seed_everything(config["run"]["seed"])
    return path


def log(path: pathlib.Path, record: dict[str, Any]) -> None:
    """Appends record as one JSON line to `path / "metrics.jsonl"`."""

    with open(path / "metrics.jsonl", "a") as file:
        file.write(json.dumps(record) + "\n")
