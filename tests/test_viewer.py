"""Tests for jepa_playground.viewer.server: the run list, one run's data, the live stream and what it refuses."""

import json
import pathlib
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any

import pytest

from jepa_playground import results
from jepa_playground.viewer import server


@pytest.fixture
def viewer(tmp_path: pathlib.Path) -> Iterator[server.Viewer]:
    (tmp_path / "runs" / "first").mkdir(parents=True)
    (tmp_path / "runs" / "first" / "config.yaml").write_text(
        "variant: lejepa\nrun: {seed: 3}\noptimization: {epochs: 2}\n"
    )
    (tmp_path / "secret.txt").write_text("outside the runs directory")
    viewer = server.Viewer(("127.0.0.1", 0), tmp_path / "runs")
    viewer.poll = 0.02
    threading.Thread(target=viewer.serve_forever, daemon=True).start()
    yield viewer
    viewer.shutdown()
    viewer.server_close()


def get(viewer: server.Viewer, path: str) -> Any:
    with urllib.request.urlopen(f"http://127.0.0.1:{viewer.server_port}{path}", timeout=5) as response:
        return json.loads(response.read())


def log(viewer: server.Viewer, text: str) -> None:
    with open(viewer.root / "first" / "metrics.jsonl", "a") as file:
        file.write(text)


def events(viewer: server.Viewer, path: str) -> Iterator[tuple[str, Any]]:
    """Yields (event name, data) from a stream; the default event is named "message"."""

    with urllib.request.urlopen(f"http://127.0.0.1:{viewer.server_port}{path}", timeout=5) as response:
        name = "message"
        for line in response:
            text = line.decode().rstrip("\n")
            if text.startswith("event: "):
                name = text.removeprefix("event: ")
            elif text.startswith("data: "):
                yield name, json.loads(text.removeprefix("data: "))
                name = "message"


@pytest.mark.parametrize(
    "path",
    ["/api/runs/..", "/api/runs/%2e%2e", "/api/runs/..%2fsecret.txt", "/../secret.txt", "/secret.txt"]
    + ["/api/runs/first/file"],
)
def test_a_path_outside_the_runs_directory_is_refused(viewer: server.Viewer, path: str) -> None:
    with pytest.raises(urllib.error.HTTPError) as error:
        get(viewer, path)

    assert error.value.code == 404


def test_a_run_deleted_while_it_is_watched_is_still_summarised(viewer: server.Viewer) -> None:
    (viewer.root / "first" / "config.yaml").unlink()

    assert viewer.summary("first")["step"] is None


def test_a_run_with_no_metrics_is_listed_with_nothing_to_draw(viewer: server.Viewer) -> None:
    (run,) = get(viewer, "/api/runs")["runs"]

    assert (run["name"], run["kind"], run["seed"], run["step"], run["series"]) == ("first", "image", 3, None, {})
    assert get(viewer, "/api/runs/first")["offset"] == 0


def test_diagnostics_logged_less_often_than_the_loss_keep_their_own_steps(viewer: server.Viewer) -> None:
    for step in range(5):
        log(viewer, json.dumps({"step": step, "epoch": 0, "loss": 1.0}) + "\n")
        if step % 3 == 0:
            log(viewer, json.dumps({"step": step, "epoch": 0, "rankme": 8.0 + step}) + "\n")

    (run,) = get(viewer, "/api/runs")["runs"]

    assert run["series"] == {"loss": [[0, 1, 2, 3, 4], [1.0] * 5], "rankme": [[0, 3], [8.0, 11.0]]}
    assert (run["step"], run["epoch"]) == (4, 1)


def test_a_run_with_phases_lists_the_series_of_its_latest_phase_and_its_page_every_phase(
    viewer: server.Viewer,
) -> None:
    (viewer.root / "first" / "config.yaml").write_text("variant: vjepa2\nphases: {pretrain: {}, cooldown: {}}\n")
    log(viewer, '{"phase": "pretrain", "step": 0, "epoch": 0, "loss": 2.0}\n')
    assert viewer.summary("first")["series"]["loss"] == [[0.0], [2.0]]

    log(viewer, '{"phase": "cooldown", "step": 0, "epoch": 0, "loss": 1.0}\n')
    assert viewer.summary("first")["series"]["loss"] == [[0.0], [1.0]]
    assert set(viewer.summary("first", keys=None)["series"]) >= {"pretrain/loss", "cooldown/loss"}


def test_a_half_written_last_line_waits_and_values_that_are_not_finite_numbers_are_left_out(
    viewer: server.Viewer,
) -> None:
    log(
        viewer,
        '{"step": 0, "epoch": 0, "loss": 2.0, "phase": null}\n{"step": 1, "loss": NaN, "lr": 0.1}\n{"step": 2, "lo',
    )

    run = get(viewer, "/api/runs/first")

    assert run["series"] == {"epoch": [[0], [0]], "loss": [[0], [2.0]], "lr": [[1], [0.1]]}
    assert (run["step"], run["status"]) == (1, "running")

    log(viewer, 'ss": 1.0, "epoch": 1}\n')

    run = get(viewer, "/api/runs/first")
    assert run["series"]["loss"] == [[0, 2], [2.0, 1.0]]
    # the last epoch has begun, and the run is finished only once its checkpoint is saved after the last record.
    assert run["status"] == "running"
    (viewer.root / "first" / "ckpt.pt").touch()
    assert get(viewer, "/api/runs/first")["status"] == "finished"


def test_a_number_that_is_not_finite_in_a_config_or_a_result_reaches_the_browser_as_null(viewer: server.Viewer) -> None:
    run = viewer.root / "first"
    (run / "config.yaml").write_text("variant: lejepa\noptimization: {epochs: 2, grad_clip: .inf}\n")
    (run / "result-probe.json").write_text('{"kind": "probe", "metrics": {"probe_acc": NaN}}')

    with urllib.request.urlopen(f"http://127.0.0.1:{viewer.server_port}/api/runs", timeout=5) as response:
        (listed,) = json.loads(response.read(), parse_constant=pytest.fail)["runs"]

    assert listed["config"]["optimization"]["grad_clip"] is None
    assert listed["results"] == {"probe": {"probe_acc": None}}


def test_a_long_series_is_thinned_and_keeps_its_latest_point(viewer: server.Viewer) -> None:
    log(viewer, "".join(json.dumps({"step": step, "loss": float(step)}) + "\n" for step in range(1001)))

    steps, values = get(viewer, "/api/runs")["runs"][0]["series"]["loss"]

    assert len(steps) <= 120
    assert (steps[-1], values[-1]) == (1000, 1000.0)


def test_appended_lines_arrive_on_the_stream_after_the_offset_it_was_opened_at(viewer: server.Viewer) -> None:
    log(viewer, '{"step": 0, "loss": 2.0}\n')
    stream = events(viewer, f"/api/runs/first/stream?offset={get(viewer, '/api/runs/first')['offset']}")

    assert next(stream) == ("status", {"status": "running", "epoch": None, "epochs": 2})
    log(viewer, '{"step": 1, "loss": 1.5}\n{"step": 2, "lo')
    assert next(stream) == ("message", [{"step": 1, "loss": 1.5}])
    log(viewer, 'ss": 1.0}\n')
    assert next(stream) == ("message", [{"step": 2, "loss": 1.0}])


def test_the_stream_says_to_start_again_when_the_metrics_file_is_replaced(viewer: server.Viewer) -> None:
    log(viewer, '{"step": 0, "loss": 2.0}\n{"step": 1, "loss": 1.5}\n')
    stream = events(viewer, "/api/runs/first/stream?offset=0")
    assert next(stream)[0] == "message"

    (viewer.root / "first" / "metrics.jsonl").write_text('{"step": 0, "loss": 9.0}\n')

    assert "reset" in [name for name, _ in stream]
    assert get(viewer, "/api/runs/first")["series"]["loss"] == [[0], [9.0]]


def test_the_result_of_a_new_snapshot_arrives_on_the_stream(viewer: server.Viewer) -> None:
    def write(step: int, accuracy: float) -> None:
        file = viewer.root / "first" / "snapshots" / str(step) / "result-knn.json"
        file.parent.mkdir(parents=True)
        result = {"schema": "jepa.result/v1", "kind": "knn", "metrics": {"accuracy": accuracy}, "config": {}}
        # renamed into place, as eval writes it, since a half written file has no curve.
        file.with_suffix(".partial").write_text(
            json.dumps(result | {"data": {"checkpoint_step": step, "snapshot": True}})
        )
        file.with_suffix(".partial").rename(file)

    stream = events(viewer, "/api/runs/first/stream")
    assert next(stream)[0] == "status"
    for step, steps, values in ((8, [8], [0.25]), (16, [8, 16], [0.25, 0.5])):
        write(step, values[-1])

        name, (curve,) = next(stream)

        assert (name, curve["steps"], curve["values"]) == ("snapshots", steps, values)
    assert get(viewer, "/api/runs/first")["snapshots"] == [curve]


def test_the_latest_media_of_each_kind_is_listed_streamed_and_served_and_nothing_else_is(viewer: server.Viewer) -> None:
    run = viewer.root / "first"
    (run / "media" / "masks").mkdir(parents=True)
    (run / "media" / "masks" / "00000001.png").write_bytes(b"0123456789")
    record = {"step": 1, "kind": "masks", "path": "media/masks/00000001.png", "meta": {}}
    (run / "media.jsonl").write_text(
        json.dumps({**record, "step": 0}) + "\n" + json.dumps(record) + "\n" + '{"step": 2, "ki'
    )
    shown = {key: record[key] for key in ("kind", "step", "path")}

    assert get(viewer, "/api/runs/first")["media"] == [shown]
    assert ("media", [shown]) in [
        next(stream) for stream in [events(viewer, "/api/runs/first/stream")] for _ in range(2)
    ]

    url = f"http://127.0.0.1:{viewer.server_port}/api/runs/first/file/"
    with urllib.request.urlopen(url + "media/masks/00000001.png", timeout=5) as response:
        assert (response.read(), response.headers["Content-Type"]) == (b"0123456789", "image/png")
    (run / "media" / "masks" / "clip.mp4").write_bytes(b"0123456789")
    outside_media = ("config.yaml", "media/../config.yaml", "media/%2e%2e/%2e%2e/%2e%2e/secret.txt", "media/masks")
    for outside in (*outside_media, "media/masks/clip.mp4"):
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(url + outside, timeout=5)
        assert error.value.code == 404


def test_runs_that_differ_only_by_seed_share_a_group_and_their_results_are_averaged(viewer: server.Viewer) -> None:
    for name, seed, lr, accuracy in (("second", 4, 0.1, 0.5), ("third", 5, 0.1, 0.7), ("other", 4, 0.2, 0.9)):
        config = {"variant": "lejepa", "run": {"name": name, "seed": seed}, "optimization": {"lr": lr}}
        (viewer.root / name).mkdir()
        (viewer.root / name / "config.yaml").write_text(json.dumps(config))
        result = {"schema": "jepa.result/v1", "kind": "knn", "metrics": {"accuracy": accuracy}, "config": config}
        (viewer.root / name / "result-knn.json").write_text(json.dumps(result | {"data": {}}))
    (viewer.root / "other" / "result-linear.json").write_text('{"schema": "jepa.result/v1", "kind": "lin')

    groups = {run["name"]: run["group"] for run in get(viewer, "/api/runs")["runs"]}
    rows = {row["name"]: row for row in get(viewer, "/api/results")}

    assert groups["second"] == groups["third"] != groups["other"]
    assert (rows["second"]["n"], rows["second"]["mean"], rows["second"]["model"]) == (2, pytest.approx(0.6), "image")
    assert (rows["other"]["n"], rows["other"]["low"], rows["other"]["high"]) == (1, None, None)


def test_the_results_of_the_runs_asked_for_are_averaged_without_the_others(viewer: server.Viewer) -> None:
    for name, seed, lr, accuracy in (
        ("a_s0", 0, 0.1, 0.5),
        ("a_s1", 1, 0.1, 0.7),
        ("a_s2", 2, 0.1, 0.9),
        ("b", 0, 1, 0),
    ):
        config = {"variant": "lejepa", "run": {"name": name, "seed": seed}, "optimization": {"lr": lr}}
        (viewer.root / name).mkdir()
        (viewer.root / name / "config.yaml").write_text(json.dumps(config))
        result = {"schema": "jepa.result/v1", "kind": "knn", "metrics": {"accuracy": accuracy}, "config": config}
        (viewer.root / name / "result-knn.json").write_text(json.dumps(result | {"data": {}}))

    (two,) = get(viewer, "/api/results?run=a_s0&run=a_s1")
    (one,) = get(viewer, "/api/results?run=a_s2")

    # with 2 seeds the 95% interval of the mean is 12.706 standard errors to each side, and the standard error is 0.1.
    assert (two["name"], two["n"], two["mean"]) == ("a", 2, pytest.approx(0.6))
    assert (two["low"], two["high"]) == (pytest.approx(-0.6706, abs=1e-3), pytest.approx(1.8706, abs=1e-3))
    assert (one["name"], one["n"], one["mean"], one["low"]) == ("a_s2", 1, 0.9, None)
    assert [row["n"] for row in get(viewer, "/api/results")] == [3, 1]
    assert get(viewer, "/api/results?run=../runs/b&run=gone") == []


def test_one_planning_run_has_the_interval_of_its_episodes(viewer: server.Viewer) -> None:
    episodes = [{"episode": i, "step": 0, "solved_at_start": False, "success": i < 48} for i in range(50)]
    result = {"schema": "jepa.result/v1", "kind": "plan", "metrics": {"success_rate": 0.96}, "episodes": episodes}
    config = {"variant": "lewm", "run": {"name": "first", "seed": 3}}
    (viewer.root / "first" / "result-plan.json").write_text(json.dumps(result | {"config": config, "data": {}}))

    (row,) = get(viewer, "/api/results")

    assert "half_width" not in row
    assert (row["n"], row["std"], row["episodes"]) == (1, None, 50)
    assert (row["low"], row["high"]) == (pytest.approx(0.865, abs=5e-4), pytest.approx(0.989, abs=5e-4))


def test_runs_that_differ_only_in_settings_that_cannot_change_a_result_share_a_group(viewer: server.Viewer) -> None:
    for name, data_dir, every, level in (("here", "data", 10, "basic"), ("there", "/mnt/data", 50, "full")):
        config = {"variant": "lejepa", "run": {"name": name}, "data": {"dataset": "cifar10", "data_dir": data_dir}}
        (viewer.root / name).mkdir()
        config["logging"] = {"log_every": every, "diagnostics_every": 10 * every, "diagnostics": level}
        (viewer.root / name / "config.yaml").write_text(json.dumps(config))

    groups = {run["name"]: run["group"] for run in get(viewer, "/api/runs")["runs"]}

    assert groups["here"] == groups["there"]


def test_runs_whose_augmentations_are_in_another_order_are_apart_in_the_groups_as_in_the_results(
    viewer: server.Viewer,
) -> None:
    flip, crop = {"flip": {"p": 0.5}}, {"crop": {"scale": 0.3}}
    for name, both in (("flip_first", {**flip, **crop}), ("crop_first", {**crop, **flip})):
        config = {"variant": "lejepa", "run": {"name": name}, "data": {"augmentations": both}}
        result = {"schema": "jepa.result/v1", "kind": "knn", "metrics": {"accuracy": 0.5}, "config": config, "data": {}}
        (viewer.root / name).mkdir()
        (viewer.root / name / "config.yaml").write_text(json.dumps(config))
        (viewer.root / name / "result-knn.json").write_text(json.dumps(result))

    groups = {run["name"]: run["group"] for run in get(viewer, "/api/runs")["runs"]}

    assert [row["n"] for row in get(viewer, "/api/results")] == [1, 1]
    assert groups["flip_first"] != groups["crop_first"]


def test_the_results_of_snapshots_are_served_against_their_steps_and_apart_from_the_finished_runs(
    viewer: server.Viewer,
) -> None:
    config = {"variant": "vjepa2", "run": {"name": "first"}, "phases": {"pretrain": {}, "cooldown": {}}}
    path = viewer.root / "first"
    (path / "config.yaml").write_text(json.dumps(config))

    def write(folder: str, accuracy: float, data: dict[str, Any]) -> None:
        (path / folder).mkdir(parents=True, exist_ok=True)
        result = {"schema": "jepa.result/v1", "kind": "knn", "metrics": {"accuracy": accuracy}, "config": config}
        (path / folder / "result-knn.json").write_text(json.dumps(result | {"data": {"k": 20, **data}}))

    for phase, steps in (("cooldown", (8, 100)), ("pretrain", (16, 100))):
        for step in steps:
            at = {"checkpoint_step": step, "checkpoint_phase": phase, "snapshot": True}
            write(f"snapshots/{phase}-{step}", step + (phase == "cooldown") / 2, at)
    write(".", 0.25, {"checkpoint_step": 100})
    (path / "snapshots" / "cooldown-100" / "result-linear.json").write_text('{"schema": "jepa.result/v1", "kind": "lin')

    curve = {"kind": "knn", "data": {"k": 20}, "metric": "accuracy", "std": [None, None], "n": [1, 1]}
    curves = [
        {**curve, "phase": "pretrain", "steps": [16, 100], "values": [16.0, 100.0]},
        {**curve, "phase": "cooldown", "steps": [8, 100], "values": [8.5, 100.5]},
    ]
    assert get(viewer, "/api/snapshots?run=first") == curves
    assert get(viewer, "/api/runs/first")["snapshots"] == curves
    assert get(viewer, "/api/runs/first")["results"] == {"knn": {"accuracy": 0.25}}
    assert [(row["n"], row["mean"]) for row in get(viewer, "/api/results")] == [(1, 0.25)]


def test_the_seeds_compare_averages_are_averaged_at_each_step_as_the_results_command_does(
    viewer: server.Viewer,
) -> None:
    # the second seed also has a step close to 1000, whose value is not one of step 1000.
    seeds = ((4, {500: 0.1, 1000: 0.25}), (3, {500: 0.3, 990: 0.9, 1000: 0.5}), (4, {1000: 0.9}))
    for seed, (epoch, accuracies) in enumerate(seeds):
        config = {"variant": "lewm", "run": {"name": f"lewm_s{seed}", "seed": seed}}
        config["optimization"] = {"max_steps": 1000}
        (viewer.root / f"lewm_s{seed}").mkdir()
        (viewer.root / f"lewm_s{seed}" / "config.yaml").write_text(json.dumps(config))
        for step, accuracy in accuracies.items():
            result = {"schema": "jepa.result/v1", "kind": "knn", "metrics": {"accuracy": accuracy}, "config": config}
            result["data"] = {"checkpoint_step": step, "checkpoint_epoch": epoch, "snapshot": True}
            file = viewer.root / f"lewm_s{seed}" / "snapshots" / str(step) / "result-knn.json"
            file.parent.mkdir(parents=True)
            file.write_text(json.dumps(result))

    (curve,) = get(viewer, "/api/snapshots?run=lewm_s0&run=lewm_s1&run=lewm_s2")
    (without_last,) = get(viewer, "/api/snapshots?run=lewm_s0&run=lewm_s1")

    assert (curve["steps"], curve["n"]) == ([500, 990, 1000], [2, 1, 3])
    assert curve["values"] == pytest.approx([0.2, 0.9, 0.55])
    assert curve["std"] == [pytest.approx(0.02**0.5), None, pytest.approx(0.1075**0.5)]
    assert (without_last["steps"], without_last["n"]) == ([500, 990, 1000], [2, 1, 2])
    assert without_last["values"] == pytest.approx([0.2, 0.9, 0.375])
    # step, n and mean of each row of the table.
    table = results.table(results.load_results(sorted(viewer.root.glob("lewm_s*/snapshots"))))
    assert [line.split()[3:6] for line in table.splitlines()[1:]] == [
        [str(step), str(n), f"{mean:.4g}"]
        for step, n, mean in zip(curve["steps"], curve["n"], curve["values"], strict=True)
    ]
    assert get(viewer, "/api/snapshots?run=../runs/lewm_s0&run=gone") == get(viewer, "/api/snapshots") == []


def test_a_metric_that_cannot_be_drawn_is_left_out_of_the_curves_and_the_rest_is_served(viewer: server.Viewer) -> None:
    path, broken = viewer.root / "first", (None, "0.5", float("nan"), float("inf"))
    for step, lr in enumerate([0.1, *broken]):
        (path / "snapshots" / str(step)).mkdir(parents=True)
        result = {"schema": "jepa.result/v1", "kind": "linear", "metrics": {"accuracy": step / 8, "lr": lr}}
        result |= {"config": {"variant": "lejepa"}, "data": {"checkpoint_step": step, "snapshot": True}}
        (path / "snapshots" / str(step) / "result-linear.json").write_text(json.dumps(result))
        (path / f"result-linear{step}.json").write_text(json.dumps(result | {"data": {"step": step}}))
    # the last snapshot has no metric that can be drawn.
    (path / "snapshots" / "5").mkdir()
    result |= {"metrics": {"lr": float("nan")}, "data": {"checkpoint_step": 5, "snapshot": True}}
    (path / "snapshots" / "5" / "result-linear.json").write_text(json.dumps(result))

    curves = get(viewer, "/api/runs/first")["snapshots"]

    assert {curve["metric"]: (curve["steps"], curve["values"]) for curve in curves} == {
        "accuracy": ([0, 1, 2, 3, 4], [0, 0.125, 0.25, 0.375, 0.5]),
        "lr": ([0], [0.1]),
    }
    assert get(viewer, "/api/snapshots?run=first") == curves
    # of the finished runs, a file with a metric that is no number at all is skipped.
    accuracies = [row["mean"] for row in get(viewer, "/api/results") if row["metric"] == "accuracy"]
    assert accuracies == [0, 0.375, 0.5]


def test_the_last_planning_evaluation_is_served_apart_from_the_other_media(viewer: server.Viewer) -> None:
    def line(kind: str, step: int, meta: dict[str, Any]) -> str:
        path = f"media/{kind}/{step:08d}.png"
        return json.dumps({"step": step, "kind": kind, "path": path, "meta": meta}) + "\n"

    old = line("plan_goal", 0, {"episodes": 1}) + line("plan", 0, {"success": [True], "distance": [0.5]})
    new = line("plan_goal", 0, {"episodes": 2}) + line("plan", 0, {"success": [False, True], "distance": [1, 2]})
    (viewer.root / "first" / "media" / "plan_goal").mkdir(parents=True)
    (viewer.root / "first" / "media.jsonl").write_text(old + new + '{"step": 1, "kind": "pl')

    assert get(viewer, "/api/runs/first/rollouts") == {
        "goal": "media/plan_goal/00000000.png",
        "settings": {"episodes": 2},
        "steps": [{"path": "media/plan/00000000.png", "success": [False, True], "distance": [1, 2]}],
    }
    assert (get(viewer, "/api/runs")["runs"][0]["rollouts"], get(viewer, "/api/runs/first")["media"]) == (True, [])


def test_an_analysis_is_served_and_its_env_listed_once_its_result_is_written(viewer: server.Viewer) -> None:
    assert get(viewer, "/api/runs/first/analysis") is None
    assert get(viewer, "/api/runs")["runs"][0]["analysis"] is None

    (viewer.root / "first" / "analysis.json").write_text(json.dumps({"env": "toy", "names": ["x", "y"]}))
    result = {"kind": "analysis", "metrics": {"r2": 0.5}, "data": {"env": "toy"}}
    (viewer.root / "first" / "result-analysis.json").write_text(json.dumps(result))
    assert get(viewer, "/api/runs/first/analysis") == {"env": "toy", "names": ["x", "y"]}
    assert get(viewer, "/api/runs")["runs"][0]["analysis"] == "toy"


def test_a_run_is_of_the_kind_its_meta_file_holds(viewer: server.Viewer) -> None:
    for name, meta in (("latents", {"kind": "world"}), ("plain", {"kind": "image"})):
        config = {"variant": "my.method", "run": {"name": name}}
        (viewer.root / name).mkdir()
        (viewer.root / name / "config.yaml").write_text(json.dumps(config))
        (viewer.root / name / "meta.json").write_text(json.dumps(meta))
        result = {"schema": "jepa.result/v1", "kind": "plan", "metrics": {"success_rate": 0.5}, "config": config}
        (viewer.root / name / "result-plan.json").write_text(json.dumps(result | {"data": {}}))

    kinds = {run["name"]: run["kind"] for run in get(viewer, "/api/runs")["runs"]}
    models = {row["name"]: row["model"] for row in get(viewer, "/api/results")}

    assert {name: kinds[name] for name in models} == models == {"latents": "world", "plain": "image"}


def test_a_run_directory_is_viewed_from_the_directory_that_holds_it_on_its_own_page(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "runs" / "my run"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text("variant: ijepa\n")

    assert server.root_and_page(run) == (run.parent.resolve(), "#run/my%20run")
    assert server.root_and_page(run.parent) == (run.parent.resolve(), "")


def test_a_port_that_is_taken_is_refused_in_one_line(
    viewer: server.Viewer, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["view", str(viewer.root), "--port", str(viewer.server_port), "--no-browser"])

    with pytest.raises(SystemExit) as exit_info:
        server.main()

    assert exit_info.value.code == 2
    assert f"view: error: cannot listen on 127.0.0.1:{viewer.server_port}: " in capsys.readouterr().err.splitlines()[-1]
