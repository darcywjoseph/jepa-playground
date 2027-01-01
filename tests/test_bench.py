"""Tests for jepa_playground.bench and jepa_playground.runtime, on tiny fake-data configs on CPU."""

import dataclasses
import json
import math
import pathlib
import re
import time
from typing import Any

import pytest
import torch

from jepa_playground import bench, run, runtime, training, variants
from jepa_playground.data import images, video
from jepa_playground.eval import diagnostics
from jepa_playground.variants.ijepa import train as ijepa_train
from tests.conftest import IJEPA_CONFIG, TINY_IMAGE_MODEL, VARIANTS, as_overrides, run_cli, shipped_config
from tests.test_train_smoke import (
    AC_CONFIG,
    LEJEPA_CONFIG,
    LEWM_CONFIG,
    TINY_LEJEPA_MODEL,
    TINY_LEWM_MODEL,
    TINY_VIDEO_MODEL,
    VJEPA2_CONFIG,
    VJEPA_CONFIG,
    assert_trained_with_ema,
    clone_state,
    record_collapse_inputs,
    same_state,
)

CPU = torch.device("cpu")
METRICS = {
    "model_step_ms_median",
    "model_step_ms_p10",
    "model_step_ms_p90",
    "model_samples_per_second",
    "parameters_trainable",
    "parameters_total",
    "loop_step_ms_median",
    "log_step_extra_ms_median",
    "log_step_extra_ms_p10",
    "log_step_extra_ms_p90",
    "log_step_share",
    "diagnostics_extra_ms_median",
    "diagnostics_extra_ms_p10",
    "diagnostics_extra_ms_p90",
    "diagnostics_share",
    "data_samples_per_second",
}
# (variant, phase) for every builder; V-JEPA 2 once per phase.
RUNS = [
    ("ijepa", None),
    ("lejepa", None),
    ("lewm", None),
    ("vjepa", None),
    ("vjepa2", "pretrain"),
    ("vjepa2", "cooldown"),
    ("vjepa2_ac", None),
]
TINY: dict[str, tuple[str, dict[str, Any]]] = {
    "ijepa": (IJEPA_CONFIG, {"data": {"batch_size": 4, "num_workers": 0}, "model": TINY_IMAGE_MODEL}),
    "lejepa": (LEJEPA_CONFIG, {"data": {"batch_size": 4, "num_workers": 0}, "model": TINY_LEJEPA_MODEL}),
    "lewm": (LEWM_CONFIG, {"data": {"batch_size": 4, "num_workers": 0}, "model": TINY_LEWM_MODEL}),
    "vjepa": (
        VJEPA_CONFIG,
        {"data": {"batch_size": 4, "num_workers": 0}, "model": {"num_frames": 4, **TINY_VIDEO_MODEL}},
    ),
    "vjepa2": (
        VJEPA2_CONFIG,
        {
            "data": {"num_workers": 0},
            "model": TINY_VIDEO_MODEL,
            "phases": {"pretrain": {"num_frames": 4, "batch_size": 4}, "cooldown": {"num_frames": 8, "batch_size": 4}},
        },
    ),
    "vjepa2_ac": (
        AC_CONFIG,
        {
            "encoder_checkpoint": None,
            "data": {"num_episodes": 6, "batch_size": 2},
            "views": {"num_frames": 4},
            "model": TINY_VIDEO_MODEL,
        },
    ),
}


def tiny_config(variant: str, data_dir: pathlib.Path, fake_data: bool = True) -> dict[str, Any]:
    """The shipped config of a variant with a tiny model on CPU; its data, if it reads any, from data_dir."""

    path, values = TINY[variant]
    if variant == "lewm":
        values = {**values, "data": {**values["data"], "fake_data": fake_data}}
    elif variant != "vjepa2_ac":
        values = {**values, "data": {**values["data"], "data_dir": str(data_dir), "fake_data": fake_data}}
    run = {"dir": str(data_dir.parent / "runs")}
    return shipped_config(path, as_overrides({**values, "runtime": {"device": "cpu"}, "run": run}))


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """A fake clock, so the timing tests do not depend on how fast the machine is. Add seconds to clock[0]."""

    now = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])
    return now


def test_warmup_steps_run_but_are_not_timed(clock: list[float]) -> None:
    calls: list[int] = []

    def step() -> None:
        calls.append(len(calls))
        if len(calls) <= 3:
            clock[0] += 0.05

    seconds, memory = bench.time_model_steps(step, warmup=3, steps=4, device=CPU)

    assert len(calls) == 7
    assert seconds == [0.0] * 4
    assert memory is None


def test_each_timed_step_includes_the_device_work_it_queued(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    """A fake asynchronous device: a step only queues 10 ms of work, which runs when the device is synchronised."""

    queued: list[float] = []

    def synchronize(device: torch.device) -> None:
        while queued:
            clock[0] += queued.pop()

    monkeypatch.setattr(runtime, "synchronize", synchronize)

    seconds, _ = bench.time_model_steps(lambda: queued.append(0.01), warmup=5, steps=3, device=CPU)

    # the step's own work, and none of the 50 ms the warmup queued
    assert seconds == pytest.approx([0.01] * 3)


class SlowStart(torch.utils.data.Dataset):
    """12 samples; the first 4 (the first 2 batches of 2) take 50 ms each to load, the rest 1 ms."""

    def __len__(self) -> int:
        return 12

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        time.sleep(0.05 if index < 4 else 0.001)
        return torch.tensor([float(index)]), 0


def test_time_data_skips_two_start_up_batches_then_times_what_is_left(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    monkeypatch.setattr(time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    loader = torch.utils.data.DataLoader(SlowStart(), batch_size=2)

    samples_per_second, timed = bench.time_data(loader, batches=20)

    assert timed == 4
    # 8 samples at 1 ms each; had a slow start-up batch been timed it would be under 80 samples/s
    assert samples_per_second == pytest.approx(1000)


class FakeWorkers(torch.utils.data.DataLoader):
    """Its workers all start together and take 1 s per batch of 2, so each second brings one batch from each."""

    def __init__(self, clock: list[float], num_workers: int, batches: int = 100) -> None:
        super().__init__(range(2 * batches), batch_size=2, num_workers=num_workers)  # type: ignore[arg-type]
        self.clock = clock

    def __iter__(self) -> Any:
        for index in range(len(self)):
            self.clock[0] = 1.0 + index // max(1, self.num_workers)
            yield torch.zeros(2), 0


@pytest.mark.filterwarnings("ignore:This DataLoader will create")
@pytest.mark.parametrize("workers", [0, 1, 2, 4, 6, 8, 12, 24])
def test_the_data_rate_is_what_the_workers_sustain_together(workers: int, clock: list[float]) -> None:
    samples_per_second, _ = bench.time_data(FakeWorkers(clock, workers), batches=20)

    assert samples_per_second == pytest.approx(2 * max(1, workers))


@pytest.mark.filterwarnings("ignore:This DataLoader will create")
def test_time_data_skips_two_batches_of_each_worker_then_times_whole_rounds(clock: list[float]) -> None:
    _, timed = bench.time_data(FakeWorkers(clock, num_workers=8, batches=36), batches=20)

    # 16 of the 36 are skipped, and the last 4 are less than one from each worker
    assert timed == 16


@pytest.mark.filterwarnings("ignore:This DataLoader will create")
def test_time_data_times_nothing_without_a_whole_round_of_the_workers(clock: list[float]) -> None:
    assert bench.time_data(FakeWorkers(clock, num_workers=8, batches=23), batches=1) == (None, 0)


def test_a_loader_too_short_to_time_is_named_and_the_model_still_reported(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = tiny_config("ijepa", tmp_path)
    config["data"]["batch_size"] = 200  # 2 batches of the 512 fake images

    result = bench.run_bench(config, warmup=1, steps=2, data_batches=1)

    assert set(result["metrics"]) == METRICS - {"data_samples_per_second"}
    assert (result["data"]["batches_timed"], result["meta"]["bottleneck"]) == (0, None)
    assert "it has 2 batches of 200, and timing needs at least 3" in caplog.text
    assert re.search(r"^data        not measured .*too short", bench.summary(result), re.MULTILINE)


@pytest.mark.parametrize(("variant", "phase"), RUNS)
def test_bench_result_reports_every_metric_and_round_trips_through_json(
    variant: str, phase: str | None, tmp_path: pathlib.Path
) -> None:
    config = tiny_config(variant, tmp_path / "no-data")

    result = bench.run_bench(config, phase, warmup=1, steps=2, data_batches=1)

    assert result["schema"] == "jepa.result/v1"
    assert result["kind"] == "bench"
    assert set(result["metrics"]) == METRICS  # no memory metric on CPU
    for name, value in result["metrics"].items():
        assert isinstance(value, int | float) and not isinstance(value, bool), name
        # noise can take a log step's extra time below 0.
        assert math.isfinite(value) and (value > 0 or name.startswith(("log_step", "diagnostics"))), name
    # LeJEPA and LeWM alone have no frozen copy of their encoder.
    frozen = result["metrics"]["parameters_total"] - result["metrics"]["parameters_trainable"]
    assert (frozen == 0) == (variant in ("lejepa", "lewm")) and frozen >= 0
    assert result["config"] == config
    assert result["data"]["batches_timed"] == 1
    assert result["meta"]["variant"] == variant
    assert result["meta"]["phase"] == phase
    slower_data = result["metrics"]["data_samples_per_second"] < result["metrics"]["model_samples_per_second"]
    assert result["meta"]["bottleneck"] == ("data" if slower_data else "model")
    assert result["meta"]["device"] == "cpu"
    assert (result["meta"]["runtime"]["amp"], result["meta"]["runtime"]["compile"]) == ("none", False)
    assert (result["meta"]["warmup"], result["meta"]["steps"]) == (1, 2)
    assert not (tmp_path / "no-data").exists()
    assert not (tmp_path / "runs").exists()

    out = tmp_path / "nested" / "result.json"
    run.write_result(result, out)
    assert out.read_text().endswith("}\n")
    assert json.loads(out.read_text()) == result


@pytest.mark.parametrize(("variant", "phase"), RUNS)
def test_the_costs_of_logging_and_of_the_diagnostics_are_what_the_methods_own_loop_spends_on_each(
    variant: str, phase: str | None, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    def taking(seconds: float, function: Any) -> Any:
        def slow(*args: Any, **kwargs: Any) -> Any:
            clock[0] += seconds
            return function(*args, **kwargs)

        return slow

    monkeypatch.setattr(training, "optimize", taking(0.1, training.optimize))
    monkeypatch.setattr(run, "log", taking(0.25, run.log))
    config = tiny_config(variant, tmp_path / "no-data")
    monkeypatch.setattr(diagnostics, "collapse_metrics", taking(0.5, diagnostics.collapse_metrics))
    config["logging"].update(log_every=5, diagnostics_every=10)
    collapse = 750

    metrics = bench.run_bench(config, phase, warmup=1, steps=3, data_batches=0)["metrics"]

    assert metrics["model_step_ms_median"] == pytest.approx(100)
    assert metrics["loop_step_ms_median"] == pytest.approx(100)
    assert metrics["log_step_extra_ms_median"] == pytest.approx(250)
    assert metrics["diagnostics_extra_ms_median"] == pytest.approx(collapse)
    ten_steps = 10 * 100 + 2 * 250 + collapse
    assert metrics["log_step_share"] == pytest.approx(2 * 250 / ten_steps)
    assert metrics["diagnostics_share"] == pytest.approx(collapse / ten_steps)


@pytest.mark.parametrize(("variant", "phase"), RUNS)
def test_the_diagnostics_are_timed_on_as_many_inputs_as_a_run_on_real_data_measures(
    variant: str, phase: str | None, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    measured = record_collapse_inputs(monkeypatch)

    bench.time_log_steps(tiny_config(variant, tmp_path / "no-data"), phase, warmup=0, steps=4, device=CPU)

    [(inputs, width)] = measured
    assert len(inputs) == 2 * width


def test_a_config_with_its_diagnostics_off_has_no_diagnostics_cost(tmp_path: pathlib.Path) -> None:
    config = tiny_config("vjepa2_ac", tmp_path / "no-data")
    config["logging"]["diagnostics_every"] = None

    result = bench.run_bench(config, warmup=1, steps=1, data_batches=0)

    assert "log_step_share" in result["metrics"]
    assert not [name for name in result["metrics"] if name.startswith("diagnostics")]
    assert re.search(r"^diagnostics not measured", bench.summary(result), re.MULTILINE)


@pytest.mark.parametrize("shared_optimize", [True, False])
def test_a_method_with_its_own_training_loop_is_stopped_and_its_log_step_not_measured(
    shared_optimize: bool, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trained: list[int] = []

    def train(config: dict[str, Any]) -> None:
        device, settings, _ = training.start(config)
        model, optimizer, loader, _ = ijepa_train.build(config, device)
        training.set_lr_and_weight_decay(optimizer, 1e-3, 0.0)
        for step, batch in zip(range(5), loader, strict=False):
            if shared_optimize:
                training.optimize(model, optimizer, ijepa_train.training_step, batch, step, device, settings)
            else:
                ijepa_train.training_step(model, batch, step)["loss"].backward()
                optimizer.step()
            trained.append(step)

    monkeypatch.setitem(variants.METHODS, "own", dataclasses.replace(variants.METHODS["ijepa"], train=train))
    config = {**tiny_config("ijepa", tmp_path / "no-data"), "variant": "own"}

    result = bench.run_bench(config, warmup=1, steps=2, data_batches=0)

    assert trained == []
    assert "log_step_share" not in result["metrics"]
    assert "log step    not measured (it needs " in bench.summary(result)

    train(config)
    assert trained == [0, 1, 2, 3, 4], "bench still stops training after it has returned"


def test_a_pretrain_phase_that_training_skips_is_reported_as_skipped(tmp_path: pathlib.Path) -> None:
    config = tiny_config("vjepa2", tmp_path / "no-data")
    model = variants.method(config).build(config, CPU, "pretrain")[0]
    config["pretrain_checkpoint"] = str(tmp_path / "ckpt-pretrain.pt")
    torch.save({"model": model.state_dict()}, config["pretrain_checkpoint"])

    skipped = bench.run_bench(config, "pretrain", warmup=1, steps=2, data_batches=0)
    trained = bench.run_bench(config, "cooldown", warmup=1, steps=2, data_batches=0)

    assert "not measured (pretrain_checkpoint is set, so training skips the pretrain phase)" in bench.summary(skipped)
    assert "log_step_share" in trained["metrics"]


@pytest.mark.parametrize(
    ("variant", "phase"), [("ijepa", None), ("lejepa", None), ("vjepa", None), ("vjepa2", "pretrain")]
)
def test_the_model_half_never_builds_the_real_dataset(
    variant: str, phase: str | None, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_only(load: Any) -> Any:
        def guarded(*args: Any, fake: bool = False, **kwargs: Any) -> Any:
            assert fake, "the real dataset was built"
            return load(*args, fake=fake, **kwargs)

        return guarded

    monkeypatch.setattr(images, "load_images", fake_only(images.load_images))
    monkeypatch.setattr(video, "load_videos", fake_only(video.load_videos))
    config = tiny_config(variant, tmp_path / "no-data", fake_data=False)

    result = bench.run_bench(config, phase, warmup=1, steps=2, data_batches=0)

    assert "data_samples_per_second" not in result["metrics"]
    assert result["meta"]["bottleneck"] is None
    assert result["data"]["batches_timed"] == 0
    assert result["data"]["fake_data"] is False
    assert not (tmp_path / "no-data").exists()


@pytest.mark.parametrize(("variant", "phase"), [("ijepa", None), ("vjepa", None), ("vjepa2", "cooldown")])
def test_a_step_trains_the_model_and_moves_the_ema_target(
    variant: str, phase: str | None, tmp_path: pathlib.Path
) -> None:
    config = tiny_config(variant, tmp_path)
    setup = bench.make_setup(config, phase, CPU, runtime.setup(CPU, config["runtime"]))
    model = setup.model
    start = clone_state(model)

    bench.time_model_steps(setup.step, warmup=0, steps=2, device=CPU)

    assert_trained_with_ema(model, start, clone_state(model))


@pytest.mark.parametrize(("num_frames", "frameskip"), [(9, 5), (4, 14)])
def test_bench_times_lewm_on_windows_of_any_length(num_frames: int, frameskip: int, tmp_path: pathlib.Path) -> None:
    config = tiny_config("lewm", tmp_path)
    config["views"]["num_frames"], config["data"]["frameskip"] = num_frames, frameskip

    metrics = bench.run_bench(config, None, warmup=1, steps=2, data_batches=1)["metrics"]

    assert {"model_samples_per_second", "log_step_share", "data_samples_per_second"} <= set(metrics)


def test_a_step_clips_gradients_as_the_method_trains_with(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tiny_config("lewm", tmp_path)
    setup = bench.make_setup(config, None, CPU, runtime.setup(CPU, config["runtime"]))
    clips: list[float] = []
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda parameters, norm: clips.append(norm))

    setup.step()

    assert clips == [config["optimization"]["grad_clip"]] == [1.0]


def test_an_ac_step_trains_the_predictor_and_leaves_the_frozen_encoder(tmp_path: pathlib.Path) -> None:
    config = tiny_config("vjepa2_ac", tmp_path)
    setup = bench.make_setup(config, None, CPU, runtime.setup(CPU, config["runtime"]))
    model = setup.model
    vit, predictor = model.get_submodule("encoder"), model.get_submodule("predictor")
    vit_start, predictor_start = clone_state(vit), clone_state(predictor)

    bench.time_model_steps(setup.step, warmup=0, steps=2, device=CPU)

    assert same_state(clone_state(vit), vit_start)
    for name, value in predictor.state_dict().items():
        assert not torch.equal(value, predictor_start[name]), f"{name} did not train"


def without_variant(config: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in config.items() if key != "variant"}


@pytest.mark.parametrize(
    ("path", "edit", "phase", "match"),
    [
        (IJEPA_CONFIG, without_variant, None, "no variant key"),
        (
            IJEPA_CONFIG,
            lambda config: {**config, "variant": "mystery"},
            None,
            "not known. Set it to one of: ijepa, lejepa, lewm, vjepa, vjepa2, vjepa2_ac.",
        ),
        (VJEPA2_CONFIG, lambda config: config, None, "--phase with one of: pretrain, cooldown"),
        (IJEPA_CONFIG, lambda config: config, "pretrain", "no phases"),
        (VJEPA2_CONFIG, lambda config: config, "warmup", "Phases: pretrain, cooldown"),
    ],
    ids=["missing-variant", "unknown-variant", "phase-missing", "phase-unwanted", "unknown-phase"],
)
def test_run_bench_refuses_a_wrong_variant_or_phase(
    path: str, edit: Any, phase: str | None, match: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in [name for name in variants.METHODS if "." in name]:
        monkeypatch.delitem(variants.METHODS, name)  # one that another test's own method registered
    with pytest.raises(ValueError, match=match):
        bench.run_bench(edit(shipped_config(path, [])), phase)


@pytest.fixture
def stubbed_run_bench(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replaces run_bench, so a CLI test never measures anything; records each call's arguments."""

    calls: list[dict[str, Any]] = []

    def stub(config: dict[str, Any], phase: str | None, warmup: int, steps: int, data_batches: int) -> dict[str, Any]:
        calls.append({"config": config, "phase": phase, "warmup": warmup, "steps": steps, "data_batches": data_batches})
        return CANNED

    monkeypatch.setattr(bench, "run_bench", stub)
    return calls


CANNED: dict[str, Any] = {
    "schema": "jepa.result/v1",
    "kind": "bench",
    "metrics": {
        "model_step_ms_median": 20.0,
        "model_step_ms_p10": 19.0,
        "model_step_ms_p90": 25.0,
        "model_samples_per_second": 200.0,
        "peak_memory_mb": 512.0,
        "parameters_trainable": 3_000_000,
        "parameters_total": 5_000_000,
        "loop_step_ms_median": 21.0,
        "log_step_extra_ms_median": 7.0,
        "log_step_extra_ms_p10": -1.0,
        "log_step_extra_ms_p90": 9.0,
        "log_step_share": 0.0066,
        "diagnostics_extra_ms_median": 80.0,
        "diagnostics_extra_ms_p10": 70.0,
        "diagnostics_extra_ms_p90": 90.0,
        "diagnostics_share": 0.0075,
        "data_samples_per_second": 100.0,
    },
    "config": {"logging": {"log_every": 50, "diagnostics_every": 500, "diagnostics": "full"}},
    "data": {"batch_size": 4, "num_workers": 2, "fake_data": False, "batches_timed": 20},
    "meta": {
        "variant": "ijepa",
        "phase": None,
        "bottleneck": "data",
        "device": "mps",
        "device_name": "Apple M5",
        "warmup": 1,
        "steps": 3,
    },
}


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([str(VARIANTS / IJEPA_CONFIG), "variant=mystery"], "which is not known"),
        ([str(VARIANTS / VJEPA2_CONFIG)], "Pass --phase"),
        ([str(VARIANTS / IJEPA_CONFIG), "--phase", "pretrain"], "no phases"),
        ([str(VARIANTS / VJEPA2_CONFIG), "--phase", "warmup"], "is not in the config"),
        ([str(VARIANTS / IJEPA_CONFIG), "optimization.lr=fast"], "optimization.lr"),
        ([str(VARIANTS / IJEPA_CONFIG), "runtime.device=gpu"], "runtime.device"),
        ([str(VARIANTS / IJEPA_CONFIG), "--steps", "0"], "--steps"),
        (["no-such-config.yaml"], "no-such-config.yaml"),
        ([str(VARIANTS / IJEPA_CONFIG), "variant=my.methd.train"], "there is no module named 'my'"),
        ([str(VARIANTS / IJEPA_CONFIG), "model.num_heads=5"], "does not divide model.embedding_dimension"),
        ([str(VARIANTS / "lewm/configs/pusht_LeWM.yaml"), "data.path=none.lance"], "data.path is 'none.lance'"),
    ],
)
def test_cli_errors_exit_2_with_one_line_and_measure_nothing(
    argv: list[str],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stubbed_run_bench: list[dict[str, Any]],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, bench.main, *argv)

    assert exit_info.value.code == 2
    last_line = capsys.readouterr().err.strip().splitlines()[-1]
    assert last_line.startswith("main: error: ") and message in last_line
    assert stubbed_run_bench == []


def test_cli_shows_a_missing_dataset_in_one_line_before_it_times_the_model(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(bench, "time_model_steps", lambda *_: pytest.fail("the model was timed"))
    missing = ("data.dataset=folder", f"data.data_dir={tmp_path / 'none'}")

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, bench.main, str(VARIANTS / IJEPA_CONFIG), "runtime.device=cpu", *missing)

    assert exit_info.value.code == 2
    last_line = capsys.readouterr().err.splitlines()[-1]
    assert last_line.startswith("main: error: ") and str(tmp_path / "none") in last_line


def test_cli_takes_flags_and_overrides_in_any_order_and_writes_the_result(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stubbed_run_bench: list[dict[str, Any]],
) -> None:
    out = tmp_path / "a" / "b.json"

    run_cli(
        monkeypatch, bench.main,
        "--steps", "3", str(VARIANTS / VJEPA2_CONFIG), "runtime.device=cpu", "--phase", "cooldown",
        "data.num_workers=2", "--warmup", "1", "--out", str(out), "--data-batches", "0",
    )  # fmt: skip

    (call,) = stubbed_run_bench
    assert (call["phase"], call["warmup"], call["steps"], call["data_batches"]) == ("cooldown", 1, 3, 0)
    assert call["config"]["runtime"]["device"] == "cpu"
    assert call["config"]["data"]["num_workers"] == 2
    assert json.loads(out.read_text()) == CANNED
    printed = capsys.readouterr().out
    assert re.search(r"^model step  20\.0 ms median \(p10 19\.0, p90 25\.0\), 200 samples/s$", printed, re.MULTILINE)
    assert re.search(
        r"^log step    \+7\.0 ms median \(p10 -1\.0, p90 \+9\.0\) .* 0\.66% of training at log_every 50$",
        printed,
        re.MULTILINE,
    )
    assert re.search(
        r"^diagnostics \+80\.0 ms median .* 0\.75% of training at diagnostics_every 500, level full$",
        printed,
        re.MULTILINE,
    )
    assert re.search(r"^bottleneck  data$", printed, re.MULTILINE)


def test_runtime_on_cpu_measures_no_memory_and_names_the_chip() -> None:
    runtime.synchronize(CPU)
    runtime.reset_peak_memory(CPU)

    assert runtime.peak_memory_bytes(CPU) is None
    assert runtime.device_name(CPU).strip()


def test_a_linux_cpu_is_named_by_its_model_and_not_its_architecture(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "cpuinfo").write_text("processor\t: 0\nmodel name\t: AMD EPYC 7B13\nprocessor\t: 1\n")
    monkeypatch.setattr(runtime.platform, "system", lambda: "Linux")
    monkeypatch.setattr(runtime.pathlib, "Path", lambda path: tmp_path / "cpuinfo")

    assert runtime.device_name(CPU) == "AMD EPYC 7B13"


mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple-silicon GPU (MPS)")


@mps
def test_runtime_on_mps_synchronizes_and_reads_the_driver_allocation() -> None:
    device = torch.device("mps")
    x = torch.ones(1024, 1024, device=device)
    (x @ x).sum()
    runtime.synchronize(device)
    runtime.reset_peak_memory(device)

    memory = runtime.peak_memory_bytes(device)

    assert isinstance(memory, int) and memory >= x.numel() * x.element_size()
    assert runtime.device_name(device).strip()


@mps
def test_bench_on_mps_reports_memory(tmp_path: pathlib.Path) -> None:
    config = tiny_config("ijepa", tmp_path / "no-data")
    config["runtime"]["device"] = "mps"

    result = bench.run_bench(config, warmup=1, steps=2, data_batches=0)

    assert result["meta"]["device"] == "mps"
    assert result["metrics"]["peak_memory_mb"] > 0
