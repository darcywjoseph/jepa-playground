"""One directory per training run: its config, metadata, metrics, media, checkpoints and result files."""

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

import av
import numpy as np
import torch
import yaml
from torchvision.io import write_png

from jepa_playground import runtime
from jepa_playground.config import RESUME_MAY_CHANGE, load_config

PACKAGE_DIR = pathlib.Path(__file__).parent
SCHEMA = "jepa.result/v1"

logger = logging.getLogger(__name__)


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


def start_run(
    config: dict[str, Any], device: torch.device, settings: runtime.Settings | None = None, kind: str = "image"
) -> pathlib.Path:
    """Starts or, with `run.resume=true`, continues the run directory, then seeds from `run.seed`.

    Args:
        kind: "world" for a world model, "image" for any other; `meta.json` keeps it for the viewer, which shows
            the two apart.

    Returns:
        The run directory. A new run writes `config.yaml` and `meta.json`. A resume adds to "resumes" in `meta.json`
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


def load_trained(path: pathlib.Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Returns the config and the last checkpoint of the run directory path, for evaluating the run.

    The checkpoint's tensors are mapped from the file, so opening it again costs nothing.

    Raises:
        FileNotFoundError: if path has no config.yaml or no ckpt.pt.
    """

    for file in ("config.yaml", "ckpt.pt"):
        if not (path / file).is_file():
            raise FileNotFoundError(f"{path / file} does not exist; give a run directory that has been trained.")
    config = load_config(str(path / "config.yaml"), check_shipped=False)
    return config, torch.load(path / "ckpt.pt", map_location="cpu", mmap=True)


def save_checkpoint(path: pathlib.Path, state: dict[str, Any], name: str = "ckpt.pt") -> None:
    """Saves state, which must hold "epoch" and "step" (the next step), as `path / name`.

    Args:
        state: may also hold "phase"; a resume keeps only the metrics records of that phase before "step".
            The checkpoint also counts the media records indexed so far, the ones a resume keeps.
    """

    media = path / "media.jsonl"
    media_records = media.read_bytes().count(b"\n") if media.exists() else 0
    file = path / name
    partial = file.with_suffix(".pt.partial")
    torch.save({**state, "media_records": media_records}, partial)
    os.replace(partial, file)  # a crash mid-save leaves the previous checkpoint whole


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


def media_file(path: pathlib.Path, kind: str, step: int, suffix: str = "png") -> pathlib.Path:
    """Returns where the run directory path keeps its media of kind at step."""

    return path / "media" / kind / f"{step:08d}.{suffix}"


def _log_media(path: pathlib.Path, kind: str, step: int, suffix: str, caption: str, meta: dict[str, Any] | None) -> Any:
    """Returns the file to write, `media/<kind>/<step>.<suffix>`, and a function that adds it to `media.jsonl`."""

    file = media_file(path, kind, step, suffix)
    file.parent.mkdir(parents=True, exist_ok=True)
    record = {"step": step, "kind": kind, "path": file.relative_to(path).as_posix(), "caption": caption}

    def index() -> None:
        index_file = path / "media.jsonl"
        line = json.dumps({**record, "meta": meta or {}}) + "\n"
        same_file = json.dumps({"path": record["path"]})[1:-1]
        lines = index_file.read_text().splitlines(keepends=True) if index_file.exists() else []
        if any(same_file in old for old in lines):
            write_text(index_file, "".join(old for old in lines if same_file not in old) + line)
            return
        with open(index_file, "a") as file:
            file.write(line)

    return file, index


def log_image(
    path: pathlib.Path, kind: str, step: int, image: torch.Tensor, caption: str = "", meta: dict[str, Any] | None = None
) -> None:
    """Writes image as `media/<kind>/<step>.png` in the run directory path and adds a line to `media.jsonl`.

    Args:
        kind: what the image shows, e.g. "masks"; one name per series of images, usable as a directory name.
            A run with phases puts the phase first, as "<phase>/<kind>", because steps restart in each.
        image: (C, H, W) with 1 or 3 channels, uint8 or a float from 0 to 1.
        meta: anything JSON can hold that a reader of the image needs.
    """

    file, index = _log_media(path, kind, step, "png", caption, meta)
    write_png(_pixels(image), str(file))
    index()


def log_video(
    path: pathlib.Path,
    kind: str,
    step: int,
    video: torch.Tensor,
    caption: str = "",
    meta: dict[str, Any] | None = None,
    fps: int = 10,
) -> None:
    """Writes video as H.264 in `media/<kind>/<step>.mp4` in the run directory path and adds a line to `media.jsonl`.

    Args:
        video: (T, C, H, W), as the image of `log_image`. An odd height or width loses its last row or column,
            because the encoding needs both even.
    """

    file, index = _log_media(path, kind, step, "mp4", caption, meta)
    pixels = _pixels(video).permute(0, 2, 3, 1)
    frames = pixels[:, : pixels.shape[1] // 2 * 2, : pixels.shape[2] // 2 * 2].contiguous().numpy()
    # faststart puts the index at the front of the file, so a browser can play it before it has all of it.
    with av.open(str(file), "w", options={"movflags": "faststart"}) as container:
        stream = container.add_stream("h264", rate=fps)
        stream.height, stream.width, stream.pix_fmt = frames.shape[1], frames.shape[2], "yuv420p"
        for frame in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        container.mux(stream.encode())
    index()


def write_text(path: pathlib.Path, text: str) -> None:
    """Writes text to path through a rename, so a reader never sees half of it."""

    partial = path.with_name(path.name + ".partial")
    partial.write_text(text)
    os.replace(partial, path)


def write_result(result: dict[str, Any], path: pathlib.Path) -> None:
    """Writes result as indented JSON with a trailing newline, creating parent directories."""

    path.parent.mkdir(parents=True, exist_ok=True)
    write_text(path, json.dumps(result, indent=2) + "\n")
