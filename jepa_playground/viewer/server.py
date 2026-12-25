"""The viewer's web server: the run list, one run's data and media, and a live stream of what it logs."""

import argparse
import hashlib
import json
import math
import pathlib
import threading
import time
import urllib.parse
import webbrowser
from array import array
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import yaml

from jepa_playground.config import experiment_settings

STATIC = pathlib.Path(__file__).parent / "static"
PAGES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}
# the world models of runs started before `meta.json` held their kind.
OLDER_WORLD_VARIANTS = {"lewm", "vjepa2_ac"}
LIST_KEYS = ("loss", "prediction_loss", "probe_acc", "knn_acc", "feature_std", "rankme")
MEDIA_TYPES = {".png": "image/png"}
ROLLOUT_KINDS = ("plan_goal", "plan")
ANALYSIS = "analysis.json"
RUNNING_SECONDS = 300


def parse(data: bytes) -> list[dict[str, float]]:
    """Returns the finite numbers of each metrics line in data that has a "step"; a line that is not JSON is skipped.

    A record with a "phase" gets its keys as "<phase>/<key>", because steps restart in each phase.
    """

    records = []
    for line in data.splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or not isinstance(record.get("step"), int):
            continue
        prefix = f"{record['phase']}/" if record.get("phase") else ""
        numbers = {
            prefix + key: value
            for key, value in record.items()
            if key != "step" and isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
        }
        records.append({"step": record["step"], **numbers})
    return records


def read_from(file: pathlib.Path, offset: int) -> bytes:
    """Returns the whole lines of file after offset; a last line still being written waits for its newline."""

    with open(file, "rb") as handle:
        handle.seek(offset)
        data = handle.read()
    return data[: data.rfind(b"\n") + 1]


def media_records(path: pathlib.Path) -> list[dict[str, Any]]:
    """Returns the whole records of `media.jsonl` in the run directory path that have a kind, a step and a path."""

    file, records = path / "media.jsonl", []
    for line in read_from(file, 0).splitlines() if file.exists() else []:
        try:
            record = json.loads(line)
            records.append({"meta": {}, **record, **{key: record[key] for key in ("kind", "step", "path")}})
        except (ValueError, KeyError, TypeError):
            continue
    return records


def latest_media(path: pathlib.Path) -> list[dict[str, Any]]:
    """Returns the last media record of each kind in the run directory path, in order of kind."""

    latest = {record["kind"]: record for record in media_records(path) if record["kind"] not in ROLLOUT_KINDS}
    return [{key: latest[kind].get(key, "") for key in ("kind", "step", "path")} for kind in sorted(latest)]


def rollouts(path: pathlib.Path) -> dict[str, Any] | None:
    """Returns the last planning evaluation logged in the run directory path, or None if there is none.

    {"goal": the path of the image of every episode's goal frame, "settings": the evaluation's settings, with the
    "columns" of episodes across each image and which episodes are "solved" at their start, "steps": for each step
    logged so far its image "path" and, per episode, "success" and "distance", with "cost" on the steps where plans
    were made}.
    """

    found = None
    for record in media_records(path):
        if record["kind"] == "plan_goal":
            found = {"goal": record["path"], "settings": record["meta"], "steps": []}
        elif record["kind"] == "plan" and found:
            found["steps"].append({"path": record["path"], **record["meta"]})
    return found


class Metrics:
    """The columns of one `metrics.jsonl`, kept in memory and extended as the file grows."""

    def __init__(self, file: pathlib.Path) -> None:
        self.file = file
        self.modified = 0.0
        self.restart(None)

    def restart(self, identity: tuple[int, int] | None) -> None:
        self.identity = identity
        self.offset = 0
        self.columns: dict[str, tuple[array[float], array[float]]] = {}

    def refresh(self) -> None:
        try:
            stat = self.file.stat()
        except FileNotFoundError:
            self.restart(None)
            return
        # shortcut: a resume that has already grown past the old length is missed, restart the viewer then.
        if (stat.st_dev, stat.st_ino) != self.identity or stat.st_size < self.offset:
            self.restart((stat.st_dev, stat.st_ino))
        self.modified = stat.st_mtime
        if stat.st_size == self.offset:
            return
        data = read_from(self.file, self.offset)
        self.offset += len(data)
        for record in parse(data):
            for key, value in record.items():
                if key != "step":
                    steps, values = self.columns.setdefault(key, (array("d"), array("d")))
                    steps.append(record["step"])
                    values.append(value)

    def series(self, keys: Any, points: int) -> dict[str, list[list[float]]]:
        """Returns {key: [steps, values]} for the keys that have data, as every n-th point so none has over `points`."""

        out: dict[str, list[list[float]]] = {}
        for key in keys:
            if key in self.columns:
                steps, values = self.columns[key]
                stride = -(-len(steps) // points)
                keep = range(len(steps) - 1, -1, -stride)[::-1]
                out[key] = [[float(steps[i]) for i in keep], [values[i] for i in keep]]
        return out

    def last(self, key: str) -> float | None:
        return self.columns[key][1][-1] if key in self.columns else None


class Viewer(ThreadingHTTPServer):
    """Serves the runs in `root`: each direct child directory that holds a `config.yaml`."""

    poll = 1.0

    def __init__(self, address: tuple[str, int], root: pathlib.Path) -> None:
        super().__init__(address, Handler)
        self.root = root
        self.metrics: dict[str, Metrics] = {}
        self.lock = threading.Lock()
        self.closing = threading.Event()

    def shutdown(self) -> None:
        self.closing.set()
        super().shutdown()

    def names(self) -> list[str]:
        return sorted(path.parent.name for path in self.root.glob("*/config.yaml"))

    def summary(self, name: str, keys: Any = LIST_KEYS, points: int = 120) -> dict[str, Any]:
        """Returns what the run list shows of a run; with keys=None, every series, for the run's own page."""

        path = self.root / name
        config = _read(path / "config.yaml", yaml.safe_load) or {}
        meta = _read(path / "meta.json", json.loads) or {}
        results, analysis_env = {}, None
        for file in sorted(path.glob("result-*.json")):
            result = _read(file, json.loads) or {}
            kind = result.get("kind", file.stem.removeprefix("result-"))
            results[kind] = result.get("metrics", {})
            if kind == "analysis" and (path / ANALYSIS).is_file():
                analysis_env = (result.get("data") or {}).get("env")

        with self.lock:
            metrics = self.metrics.setdefault(name, Metrics(path / "metrics.jsonl"))
            metrics.refresh()
            # the run list shows the series of a run's latest phase under their plain keys.
            logged = [phase for phase in config.get("phases") or {} if f"{phase}/epoch" in metrics.columns]
            prefix = f"{logged[-1]}/" if logged and keys is not None else ""
            listed = metrics.columns if keys is None else [prefix + key for key in keys]
            series = {key.removeprefix(prefix): value for key, value in metrics.series(listed, points).items()}
            step, epoch = max((steps[-1] for steps, _ in metrics.columns.values()), default=None), metrics.last("epoch")
            offset, modified = metrics.offset, metrics.modified
        # training saves its checkpoint after the last record of an epoch, and of the run.
        checkpoint = path / "ckpt.pt"
        saved = checkpoint.is_file() and checkpoint.stat().st_mtime >= modified
        started = (file.stat().st_mtime for file in path.glob("*") if file.name in ("meta.json", "config.yaml"))
        modified = max([modified, *started])

        optimization = config.get("optimization") or {}
        epochs, max_steps = optimization.get("epochs"), optimization.get("max_steps")
        log_every = (config.get("logging") or {}).get("log_every") or 1
        # shortcut: a run with phases, or with no metrics, counts as finished once it has a result file.
        if step is None or config.get("phases"):
            finished = bool(results)
        else:
            at_end = (epochs and epoch is not None and epoch + 1 >= epochs) or (
                max_steps and step + log_every >= max_steps
            )
            finished = bool(saved and at_end)
        age = time.time() - modified
        summary = {
            "name": name,
            "variant": config.get("variant"),
            "kind": run_kind(meta, config),
            "seed": (config.get("run") or {}).get("seed"),
            "group": hashlib.sha1(
                json.dumps(experiment_settings(config), sort_keys=True, default=str).encode()
            ).hexdigest()[:12],
            "config": config,
            "status": "finished" if finished else "running" if age < RUNNING_SECONDS else "stale",
            "age": age,
            "step": None if step is None else int(step),
            "epoch": None if epoch is None else int(epoch) + 1,
            "epochs": epochs,
            "results": results,
            "rollouts": (path / "media" / "plan_goal").is_dir(),
            "analysis": analysis_env,
            "series": series,
        }
        if keys is None:
            summary |= {"meta": meta, "offset": offset, "steps_per_second": None}
            summary["media"] = latest_media(path)
            summary["snapshots"] = self.snapshots([name])
            # shortcut: no time is logged per record, so this is the average since the start, pauses included,
            # and a resumed run has none.
            if step and "resumes" not in meta and isinstance(meta.get("time"), str):
                seconds = modified - datetime.fromisoformat(meta["time"]).timestamp()
                summary["steps_per_second"] = step / seconds if seconds > 0 else None
        return summary

    def snapshots(self, names: list[str]) -> list[dict[str, Any]]:
        """Returns what `jepa_playground.results.curves` does of the snapshots of the runs in names, taken together."""

        from jepa_playground import results, run

        files = [file for name in names for file in sorted((self.root / name).glob("snapshots/*/result-*.json"))]
        found = [_read(file, json.loads) for file in files]
        return results.curves([one for one in found if isinstance(one, dict) and one.get("schema") == run.SCHEMA])

    def results(self) -> list[dict[str, Any]]:
        """Returns the rows `jepa_playground.results` prints for every run, each with the "model" kind it belongs to."""

        from jepa_playground import results

        loaded = []
        for file in sorted(file for name in self.names() for file in (self.root / name).glob("result-*.json")):
            try:
                found = results.load_results([file])
            except (OSError, ValueError):
                continue
            meta = _read(file.parent / "meta.json", json.loads) or {}
            loaded += [(run_kind(meta, result["config"]), result) for result in found]
        rows = []
        for model in ("image", "world"):
            mine = [result for kind, result in loaded if kind == model]
            rows += [{**row, "model": model} for row in results.aggregate(mine)]
        return rows


def run_kind(meta: dict[str, Any], config: dict[str, Any]) -> str:
    """Returns "world" or "image": the kind the run's `meta.json` holds, or what its variant says for an older run."""

    older = "world" if config.get("variant") in OLDER_WORLD_VARIANTS else "image"
    return str(meta.get("kind") or older)


def _read(file: pathlib.Path, load: Any) -> Any:
    """Returns the loaded file, or None if it is missing or half written."""

    try:
        return load(file.read_text())
    except (OSError, ValueError, yaml.YAMLError):
        return None


def finite_json(value: Any) -> bytes:
    """Returns value as JSON with null for NaN and Infinity, which a config or a result can hold and browsers refuse."""

    return json.dumps(json.loads(json.dumps(value), parse_constant=lambda _: None)).encode()


class Handler(BaseHTTPRequestHandler):
    server: Viewer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        url = urllib.parse.urlsplit(self.path)
        parts = [urllib.parse.unquote(part) for part in url.path.split("/")[1:]]
        if url.path in PAGES:
            name, kind = PAGES[url.path]
            self.send(200, (STATIC / name).read_bytes(), f"{kind}; charset=utf-8")
        elif parts == ["api", "runs"]:
            self.send_json(
                {"root": str(self.server.root), "runs": [self.server.summary(n) for n in self.server.names()]}
            )
        elif parts == ["api", "results"]:
            self.send_json(self.server.results())
        elif parts == ["api", "snapshots"]:
            asked = urllib.parse.parse_qs(url.query).get("run", [])
            self.send_json(self.server.snapshots([name for name in self.server.names() if name in asked]))
        elif parts[:2] == ["api", "runs"] and len(parts) >= 3 and parts[2] in self.server.names():
            if len(parts) == 3:
                self.send_json(self.server.summary(parts[2], keys=None, points=1000))
            elif parts[3] == "file" and len(parts) > 4:
                self.send_media(parts[2], url.path.split("/file/", 1)[1])
            elif parts[3:] == ["rollouts"]:
                self.send_json(rollouts(self.server.root / parts[2]))
            elif parts[3:] == ["analysis"]:
                file = self.server.root / parts[2] / ANALYSIS
                self.send(200, file.read_bytes() if file.is_file() else b"null", "application/json")
            elif parts[3] == "stream" and len(parts) == 4:
                query = urllib.parse.parse_qs(url.query)
                start = self.headers.get("Last-Event-ID") or query.get("offset", ["0"])[0]
                self.stream(parts[2], int(start) if start.isdigit() else 0)
            else:
                self.send(404, b"not found", "text/plain")
        else:
            self.send(404, b"not found", "text/plain")

    def send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        for name, value in {
            "Content-Type": kind,
            "Content-Length": str(len(body)),
            "Cache-Control": "no-store",
        }.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def send_media(self, name: str, quoted: str) -> None:
        """Sends an image of the run's `media/` directory."""

        media = (self.server.root / name / "media").resolve()
        file = (self.server.root / name / urllib.parse.unquote(quoted)).resolve()
        if not (file.is_relative_to(media) and file.is_file() and file.suffix in MEDIA_TYPES):
            self.send(404, b"not found", "text/plain")
            return
        self.send(200, file.read_bytes(), MEDIA_TYPES[file.suffix])

    def send_json(self, value: Any) -> None:
        self.send(200, finite_json(value), "application/json")

    def stream(self, name: str, offset: int) -> None:
        """Sends server-sent events until the reader leaves: the records after byte `offset`, then each new batch.

        Events: the default one carries a JSON list of records and has the next offset as its id; "status" carries
        the run's status, "media" its latest media of each kind and "snapshots" what `Viewer.snapshots` returns of it,
        each whenever it changes; "reset" says the file was replaced or cut, so the reader should start again.
        """

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        file, status = self.server.root / name / "metrics.jsonl", None
        media: list[dict[str, Any]] = []
        snapshots = b"[]"
        try:
            while not self.server.closing.is_set():
                size = file.stat().st_size if file.exists() else 0
                if size < offset:
                    self.wfile.write(b"event: reset\ndata: {}\n\n")
                    return
                data = read_from(file, offset) if size > offset else b""
                if data:
                    offset += len(data)
                    self.wfile.write(f"id: {offset}\ndata: {json.dumps(parse(data))}\n\n".encode())
                summary = self.server.summary(name, keys=())
                now = {key: summary[key] for key in ("status", "epoch", "epochs")}
                if now != status:
                    status = now
                    self.wfile.write(f"event: status\ndata: {json.dumps(now)}\n\n".encode())
                shown = latest_media(self.server.root / name)
                if shown != media:
                    media = shown
                    self.wfile.write(f"event: media\ndata: {json.dumps(shown)}\n\n".encode())
                curves = finite_json(self.server.snapshots([name]))
                if curves != snapshots:
                    snapshots = curves
                    self.wfile.write(b"event: snapshots\ndata: " + curves + b"\n\n")
                self.wfile.write(b": waiting\n\n")  # a write is the only way to notice that the reader has left
                self.wfile.flush()
                self.server.closing.wait(self.server.poll)
        except OSError:
            pass


def root_and_page(path: pathlib.Path) -> tuple[pathlib.Path, str]:
    """Returns the directory of runs to serve and the page to open: a run directory opens its own page."""

    path = path.resolve()
    if (path / "config.yaml").is_file():
        return path.parent, f"#run/{urllib.parse.quote(path.name)}"
    return path, ""


def main() -> None:
    parser = argparse.ArgumentParser(description="A local web viewer for a directory of runs.")
    parser.add_argument(
        "runs", type=pathlib.Path, help="the directory holding the run directories, or one of them, e.g. runs/"
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1, this machine only)"
    )
    parser.add_argument("--port", type=int, default=8642, help="port to listen on (default 8642)")
    parser.add_argument("--no-browser", action="store_true", help="do not open the page in a browser")
    args = parser.parse_args()
    if not args.runs.is_dir():
        parser.error(f"{args.runs} is not a directory.")

    root, page = root_and_page(args.runs)
    try:
        server = Viewer((args.host, args.port), root)
    except (OSError, OverflowError) as error:  # the port is taken or is no port
        parser.error(f"cannot listen on {args.host}:{args.port}: {error}")
    url = f"http://{args.host}:{server.server_port}/{page}"
    print(f"viewing {args.runs} at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
