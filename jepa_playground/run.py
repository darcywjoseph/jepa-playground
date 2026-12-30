"""One directory per training run: its config, metadata, metrics, media, checkpoints, snapshots and result files."""

import importlib.metadata
import json
import logging
import os
import pathlib
import platform
import random
import shutil
import subprocess
import sys
import zlib
from datetime import UTC, datetime
from typing import Any

import numpy as np
import torch
import yaml
from torchvision.io import write_png

from jepa_playground import components, runtime
from jepa_playground.config import RESUME_MAY_CHANGE, compared, load_config

PACKAGE_DIR = pathlib.Path(__file__).parent
SCHEMA = "jepa.result/v1"

# what the eval command writes in evaluation_dir: results and caches.
EVALUATION_FILES = ("result-*.json", "analysis.json", "features-*.pt", "latents.pt")

logger = logging.getLogger(__name__)


def run_dir(config: dict[str, Any]) -> pathlib.Path:
    """Returns `<run.dir>/<run.name>`."""

    return pathlib.Path(config["run"]["dir"]) / config["run"]["name"]


def check_seed(seed: int) -> None:
    """Raises ValueError unless seed fits in the 32 bits NumPy allows."""

    if not 0 <= seed < 2**32:
        raise ValueError(f"run.seed is {seed}. Set it from 0 to {2**32 - 1}.")


def seed_everything(seed: int) -> None:
    """Seeds Python `random`, NumPy and torch."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_epoch(seed: int, epoch: int, phase: str = "") -> None:
    """Seeds as `seed_everything` does, from the run seed, the phase and the epoch."""

    seed_everything(zlib.crc32(f"{seed}/{phase}/{epoch}".encode()))


def git_state(directory: pathlib.Path = PACKAGE_DIR) -> tuple[str | None, bool | None]:
    """Returns (HEAD commit, whether the work tree has changes) for the repo holding directory, or (None, None).

    A directory the repo does not track, such as a copy installed into a virtual environment inside another
    repo, gives (None, None), so that repo's commit is not taken for the package's.
    """

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=directory, capture_output=True, text=True, check=True).stdout

    try:
        git("ls-files", "--error-unmatch", ".")
        return git("rev-parse", "HEAD").strip(), bool(git("status", "--porcelain").strip())
    except (OSError, subprocess.CalledProcessError):
        return None, None


def package_version() -> str | None:
    """Returns the installed version of this package, or None if it runs from source that was never installed."""

    try:
        return importlib.metadata.version("jepa-playground")
    except importlib.metadata.PackageNotFoundError:
        return None


def run_metadata(device: torch.device, settings: runtime.Settings | None = None) -> dict[str, Any]:
    """Returns where and how a run started: git state, command line, versions, device, speed settings, UTC time."""

    commit, dirty = git_state()
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "argv": list(sys.argv),
        "jepa_playground": package_version(),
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
        ValueError: if it does and the run's config.yaml or meta.json is missing, or the config differs from
            the run's outside RESUME_MAY_CHANGE.
    """

    path = run_dir(config)
    if not (config["run"]["resume"] and any(path.glob("ckpt*.pt"))):
        return False

    missing = [name for name in ("config.yaml", "meta.json") if not (path / name).is_file()]
    if missing:
        raise ValueError(f"run.resume=true found a checkpoint in {path}, but no {' or '.join(missing)} to resume with.")
    saved = yaml.safe_load((path / "config.yaml").read_text())
    components.record_defaults(saved)  # an older run may not have saved them all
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
        elif compared(key, value) != compared(key, saved_value) and key not in RESUME_MAY_CHANGE:
            return key
    return None


def start_run(
    config: dict[str, Any], device: torch.device, settings: runtime.Settings | None = None, kind: str = "image"
) -> pathlib.Path:
    """Starts or, with `run.resume=true`, continues the run directory, then seeds from `run.seed`.

    Args:
        kind: "world" for a world model, "image" for any other; `meta.json` keeps it for the viewer, which shows
            the two apart.

    Returns:
        The run directory. A new run writes `config.yaml` and `meta.json` and deletes what is left of a run that was
        there before: its metrics, media, snapshots and EVALUATION_FILES. A resume adds to "resumes" in `meta.json`
        and drops the `metrics.jsonl` and `media.jsonl` records that no checkpoint covers. A resume on another device,
        amp, compile or number of workers than the run started on logs a warning, as its results will differ from an
        uninterrupted run's.
    Raises:
        FileExistsError: if the directory holds a run that has trained a step and `run.resume` is false. A run that
            stopped before its first step, on a missing dataset say, is started again in place.
        ValueError: if resuming with a config that differs from the run's, see `check_resume`.
    """

    path = run_dir(config)
    metrics = path / "metrics.jsonl"
    trained = any(path.glob("ckpt*.pt")) or (metrics.exists() and metrics.stat().st_size > 0)
    if not config["run"]["resume"] and trained:
        raise FileExistsError(
            f"{path} already holds a run. Pick another name, e.g. run.name=<other>, or resume it with run.resume=true."
        )

    if check_resume(config):
        meta = json.loads((path / "meta.json").read_text())
        resumed = run_metadata(device, settings)
        saved = yaml.safe_load((path / "config.yaml").read_text())
        # a hand-written loop's config need not have a data section.
        workers, saved_workers = (c.get("data", {}).get("num_workers") for c in (config, saved))
        for now, before in ((_setup(resumed), _setup(meta)), (f"{workers} workers", f"{saved_workers} workers")):
            if now != before:
                logger.warning(
                    f"run.resume=true continues on {now}, but the run started on {before}, "
                    "so it will not end as an uninterrupted run would."
                )
        meta.setdefault("resumes", []).append(resumed)
        (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        _drop_uncovered_records(path)
    else:
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        meta = {**run_metadata(device, settings), "kind": kind}
        (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        (path / "metrics.jsonl").unlink(missing_ok=True)
        (path / "media.jsonl").unlink(missing_ok=True)
        shutil.rmtree(path / "media", ignore_errors=True)
        shutil.rmtree(path / "snapshots", ignore_errors=True)
        for pattern in EVALUATION_FILES:
            for file in path.glob(pattern):
                file.unlink()

    seed_everything(config["run"]["seed"])
    return path


def _setup(meta: dict[str, Any]) -> str:
    """Returns the device, amp and compile that run metadata records, e.g. "cuda with amp bf16, compile false"."""

    runtime = meta.get("runtime") or {}
    parts = [f"{name} {str(runtime[name]).lower()}" for name in ("amp", "compile") if name in runtime]
    return f"{meta['device']} with {', '.join(parts)}" if parts else meta["device"]


def _drop_uncovered_records(path: pathlib.Path) -> None:
    """Drops each metrics record whose step is not before the "step" of a checkpoint with the record's "phase",
    and each media record indexed after the last checkpoint was saved."""

    covered: dict[str | None, int] = {}
    media_records: int | None = None
    for file in path.glob("ckpt*.pt"):  # not the features-*.pt caches
        state = torch.load(file, map_location="cpu", mmap=True)
        covered[state.get("phase")] = max(state["step"], covered.get(state.get("phase"), 0))
        if "media_records" in state:
            media_records = max(state["media_records"], media_records or 0)

    media = path / "media.jsonl"
    if media_records is not None and media.exists():
        media.write_text("".join(media.read_text().splitlines(keepends=True)[:media_records]))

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
    logger.info(f"resuming {file} after epoch {state['epoch']}, at step {state['step']}")
    return state


def load_trained(path: pathlib.Path, name: str = "ckpt.pt") -> tuple[dict[str, Any], dict[str, Any]]:
    """Returns the config and the checkpoint `path / name` of the run directory path, for evaluating the run.

    The checkpoint's tensors are mapped from the file and read only when used.

    Args:
        name: the last checkpoint, or a snapshot as `snapshots` names it.

    Raises:
        FileNotFoundError: if path has no config.yaml or no such checkpoint.
    """

    config_file, checkpoint_file = [_trained_file(path, file) for file in ("config.yaml", name)]
    config = load_config(str(config_file), check_shipped=False)
    return config, torch.load(checkpoint_file, map_location="cpu", mmap=True)


def _trained_file(path: pathlib.Path, name: str) -> pathlib.Path:
    """Returns `path / name`, or raises FileNotFoundError if the run directory path does not hold it."""

    file = path / name
    if not file.is_file():
        raise FileNotFoundError(f"{file} does not exist; give a run directory that has been trained.")
    return file


def snapshots(path: pathlib.Path) -> dict[tuple[str | None, int], str]:
    """Returns the name of each snapshot in the run directory path, by its phase and step, in the order of training.

    The phase is None for a run without phases. Any other file in the folder is left out.

    Raises:
        FileNotFoundError: if path has no config.yaml.
    """

    phases = list(yaml.safe_load(_trained_file(path, "config.yaml").read_text()).get("phases") or [""])
    found = {}
    for file in (path / "snapshots").glob("*.pt"):
        phase, _, step = file.stem.rpartition("-")
        if phase in phases and step.isdecimal():
            found[phases.index(phase), int(step)] = f"snapshots/{file.name}"
    return {(phases[index] or None, step): name for (index, step), name in sorted(found.items())}


def evaluation_dir(path: pathlib.Path, name: str = "ckpt.pt") -> pathlib.Path:
    """Returns where the results and caches of the checkpoint `path / name` go.

    That is the run directory for `ckpt.pt`. A snapshot has a directory of its own, `snapshots/<step>`, so nothing
    measured on it is taken for another step's or for the finished run's.
    """

    return path if name == "ckpt.pt" else (path / name).with_suffix("")


def save_checkpoint(path: pathlib.Path, state: dict[str, Any], name: str = "ckpt.pt") -> None:
    """Saves state, which must hold "epoch" and "step" (the next step), as `path / name`.

    Args:
        state: may also hold "phase"; a resume keeps only the metrics records of that phase before "step".
            The checkpoint also counts the media records indexed so far, the ones a resume keeps.
    """

    media = path / "media.jsonl"
    media_records = media.read_bytes().count(b"\n") if media.exists() else 0
    save(path / name, {**state, "media_records": media_records})


def save_snapshot(path: pathlib.Path, state: dict[str, Any]) -> None:
    """Saves state, a checkpoint without what only training needs, as `snapshots/<step>.pt` in the run directory path.

    A state with a "phase" is saved as `snapshots/<phase>-<step>.pt`, because steps restart in each. The config saved
    with it is the one the run started with, so a resumed run writes the same file.
    """

    phase = f"{state['phase']}-" if "phase" in state else ""
    file = path / "snapshots" / f"{phase}{state['step']:08d}.pt"
    file.parent.mkdir(exist_ok=True)
    save(file, {**state, "config": yaml.safe_load((path / "config.yaml").read_text())})


def save(file: pathlib.Path, state: Any) -> None:
    """Saves state to file through a rename, so a stop mid-save leaves the file as it was, never half of one."""

    partial = file.with_name(file.name + ".partial")
    torch.save(state, partial)
    os.replace(partial, file)


def log(path: pathlib.Path, record: dict[str, Any]) -> None:
    """Appends record as one JSON line to `path / "metrics.jsonl"`."""

    with open(path / "metrics.jsonl", "a") as file:
        file.write(json.dumps(record) + "\n")


def _pixels(media: torch.Tensor) -> torch.Tensor:
    """Returns media as uint8 on the CPU with 3 channels at dimension -3; floats are taken as 0 to 1."""

    media = media.detach().cpu()
    if media.dtype != torch.uint8:
        media = (media.float().clamp(0, 1) * 255).round().to(torch.uint8)
    if media.shape[-3] not in (1, 3):
        raise ValueError(f"media needs 1 or 3 channels at dimension -3, but its shape is {tuple(media.shape)}.")
    return media.expand(*media.shape[:-3], 3, -1, -1)


def media_file(path: pathlib.Path, kind: str, step: int) -> pathlib.Path:
    """Returns where the run directory path keeps its image of kind at step."""

    return path / "media" / kind / f"{step:08d}.png"


def log_image(
    path: pathlib.Path, kind: str, step: int, image: torch.Tensor, meta: dict[str, Any] | None = None
) -> None:
    """Writes image as `media/<kind>/<step>.png` in the run directory path and adds a line to `media.jsonl`.

    Args:
        kind: what the image shows, e.g. "masks"; one name per series of images, usable as a directory name.
            A run with phases puts the phase first, as "<phase>/<kind>", because steps restart in each.
        image: (C, H, W) with 1 or 3 channels, uint8 or a float from 0 to 1.
        meta: anything JSON can hold that a reader of the image needs.
    """

    file = media_file(path, kind, step)
    file.parent.mkdir(parents=True, exist_ok=True)
    write_png(_pixels(image), str(file))

    index = path / "media.jsonl"
    relative = file.relative_to(path).as_posix()
    line = json.dumps({"step": step, "kind": kind, "path": relative, "meta": meta or {}}) + "\n"
    same_file = json.dumps({"path": relative})[1:-1]
    lines = index.read_text().splitlines(keepends=True) if index.exists() else []
    if any(same_file in old for old in lines):
        write_text(index, "".join(old for old in lines if same_file not in old) + line)
        return
    with open(index, "a") as records:
        records.write(line)


def write_text(path: pathlib.Path, text: str) -> None:
    """Writes text to path through a rename, so a reader never sees half of it."""

    partial = path.with_name(path.name + ".partial")
    partial.write_text(text)
    os.replace(partial, path)


def write_result(result: dict[str, Any], path: pathlib.Path) -> None:
    """Writes result as indented JSON with a trailing newline, creating parent directories."""

    path.parent.mkdir(parents=True, exist_ok=True)
    write_text(path, json.dumps(result, indent=2) + "\n")
