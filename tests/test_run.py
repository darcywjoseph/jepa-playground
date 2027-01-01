"""Tests for jepa_playground.run: the run directory, its metrics log and seeding."""

import importlib.metadata
import json
import logging
import pathlib
import random
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from torch import nn
from torchvision.io import decode_image

from jepa_playground import run, runtime
from jepa_playground.config import load_config
from tests.conftest import IJEPA_CONFIG, VARIANTS, Crash, read_jsonl

CPU = torch.device("cpu")
META = {"git_commit", "git_dirty", "argv", "jepa_playground", "python", "torch", "platform", "device", "device_name"}
META |= {"runtime", "time", "kind"}


def config_in(directory: pathlib.Path, *overrides: str) -> dict[str, Any]:
    return load_config(str(VARIANTS / IJEPA_CONFIG), [f"run.dir={directory}", "run.name=first", *overrides])


def test_start_run_writes_a_config_that_loads_back_equal_and_the_run_metadata(tmp_path: pathlib.Path) -> None:
    config = config_in(tmp_path)

    path = run.start_run(config, CPU)

    assert path == tmp_path / "first"
    assert load_config(str(path / "config.yaml")) == config
    meta = json.loads((path / "meta.json").read_text())
    assert set(meta) == META
    assert meta["device"] == "cpu"
    assert meta["jepa_playground"] == importlib.metadata.version("jepa-playground")


def test_a_second_run_with_the_same_name_is_refused_and_leaves_the_first_untouched(tmp_path: pathlib.Path) -> None:
    path = run.start_run(config_in(tmp_path), CPU)
    run.log(path, {"step": 0, "loss": 1.5})
    before = {child.name: child.read_bytes() for child in path.iterdir()}

    with pytest.raises(FileExistsError):
        run.start_run(config_in(tmp_path, "optimization.lr=0.5"), CPU)

    assert {child.name: child.read_bytes() for child in path.iterdir()} == before


def test_a_run_that_stopped_before_its_first_step_is_started_again_in_place(tmp_path: pathlib.Path) -> None:
    path = run.start_run(config_in(tmp_path), CPU)

    assert run.start_run(config_in(tmp_path, "optimization.lr=0.5"), CPU) == path
    assert yaml.safe_load((path / "config.yaml").read_text())["optimization"]["lr"] == 0.5


def test_a_run_started_again_in_place_drops_what_was_measured_on_the_model_before(tmp_path: pathlib.Path) -> None:
    path = run.start_run(config_in(tmp_path), CPU)
    fresh = {child.name for child in path.iterdir()}
    (path / "snapshots" / "00000004").mkdir(parents=True)
    measured = ("result-knn.json", "result-plan-grad.json", "features-train.pt", "latents.pt", "analysis.json")
    for name in (*measured, "snapshots/00000004/result-knn.json", "notes.txt"):
        (path / name).write_text("of the model before")

    run.start_run(config_in(tmp_path, "run.resume=true"), CPU)

    assert {child.name for child in path.iterdir()} == fresh | {"notes.txt"}


def test_a_new_run_is_refused_in_a_directory_that_holds_only_a_checkpoint(tmp_path: pathlib.Path) -> None:
    config = config_in(tmp_path)
    path = run.run_dir(config)
    path.mkdir()
    (path / "ckpt.pt").write_bytes(b"left by an earlier run")

    with pytest.raises(FileExistsError, match="already holds a run"):
        run.start_run(config, CPU)

    assert [child.name for child in path.iterdir()] == ["ckpt.pt"]


def test_log_appends_one_json_line_per_call(tmp_path: pathlib.Path) -> None:
    records = [{"step": 0, "loss": 1.5}, {"step": 1, "loss": 1.25}]

    for record in records:
        run.log(tmp_path, record)

    assert read_jsonl(tmp_path / "metrics.jsonl") == records


def test_seed_everything_repeats_torch_numpy_and_random_draws() -> None:
    def draws() -> tuple[list[float], ...]:
        return torch.rand(3).tolist(), np.random.rand(3).tolist(), [random.random() for _ in range(3)]

    run.seed_everything(7)
    first = draws()
    run.seed_everything(7)
    again = draws()
    run.seed_everything(8)
    other = draws()

    assert again == first
    assert all(a != b for a, b in zip(first, other, strict=True))


def test_the_same_epoch_of_two_phases_draws_different_numbers() -> None:
    run.seed_epoch(0, 0, "pretrain")
    pretrain = torch.rand(3)
    run.seed_epoch(0, 0, "cooldown")
    assert not torch.equal(torch.rand(3), pretrain)


def test_the_starting_weights_of_a_run_follow_its_seed(tmp_path: pathlib.Path) -> None:
    def weights(name: str, seed: int, *overrides: str) -> torch.Tensor:
        run.start_run(config_in(tmp_path, f"run.name={name}", f"run.seed={seed}", *overrides), CPU)
        return nn.Linear(2, 2).weight

    first = weights("first", 0)
    assert torch.equal(weights("again", 0), first)
    assert not torch.equal(weights("other", 1), first)
    run.save_checkpoint(tmp_path / "first", {"step": 0})
    assert torch.equal(weights("first", 0, "run.resume=true"), first)


def test_git_state_is_null_outside_a_repository(tmp_path: pathlib.Path) -> None:
    assert run.git_state(tmp_path) == (None, None)


def test_git_state_is_that_of_a_checkout_and_null_for_a_copy_installed_inside_another_repository(
    tmp_path: pathlib.Path,
) -> None:
    def git(*args: str) -> str:
        command = ["git", "-c", "user.name=a", "-c", "user.email=a@b", "-c", "commit.gpgsign=false", *args]
        return subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True).stdout.strip()

    checkout, installed = tmp_path / "jepa_playground", tmp_path / ".venv" / "site-packages" / "jepa_playground"
    for package in (checkout, installed):
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
    git("init", "-q")
    git("add", "jepa_playground")
    git("commit", "-q", "-m", "first")

    assert run.git_state(checkout) == (git("rev-parse", "HEAD"), True)
    assert run.git_state(installed) == (None, None)


def toy_loop(config: dict[str, Any], crash_at: int | None = None) -> nn.Linear:
    """A user's own training loop on jepa_playground.run: 2 epochs of 3 steps on data drawn in the loop."""

    path = run.start_run(config, CPU)
    model = nn.Linear(config["width"], 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    state = run.load_checkpoint(path)
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    first_epoch, step = (0, 0) if state is None else (state["epoch"] + 1, state["step"])

    for epoch in range(first_epoch, 2):
        run.seed_epoch(config["run"]["seed"], epoch)
        for _ in range(3):
            if step == crash_at:
                raise Crash
            x = torch.randn(8, config["width"])
            loss = (model(x) - x.sum(dim=1, keepdim=True)).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            run.log(path, {"step": step, "epoch": epoch, "loss": loss.item()})
            run.log_image(path, "weights", step, model.weight.detach().sigmoid().expand(3, 1, -1))
            step += 1
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "step": step}
        run.save_checkpoint(path, {**state, "config": config})
    return model


def test_a_hand_written_loop_crashed_in_epoch_1_and_resumed_ends_as_an_uninterrupted_one(
    tmp_path: pathlib.Path,
) -> None:
    def config(name: str, resume: bool = False, width: int = 4) -> dict[str, Any]:
        return {"run": {"name": name, "dir": str(tmp_path), "seed": 0, "resume": resume}, "width": width}

    straight = toy_loop(config("straight")).state_dict()
    with pytest.raises(Crash):
        toy_loop(config("crashed"), crash_at=5)
    resumed = toy_loop(config("crashed", resume=True)).state_dict()

    assert all(torch.equal(resumed[key], straight[key]) for key in straight)
    metrics = [(tmp_path / name / "metrics.jsonl").read_text() for name in ("straight", "crashed")]
    assert metrics[0] == metrics[1]
    assert [json.loads(line)["step"] for line in metrics[1].splitlines()] == list(range(6))
    media = [read_jsonl(tmp_path / name / "media.jsonl") for name in ("straight", "crashed")]
    assert media[0] == media[1]
    assert [record["step"] for record in media[1]] == list(range(6))
    with pytest.raises(ValueError, match="width"):
        toy_loop(config("crashed", resume=True, width=5))


def test_a_resume_may_move_or_convert_its_dataset_but_not_read_another(tmp_path: pathlib.Path) -> None:
    def config(dataset: str, resume: bool = True) -> dict[str, Any]:
        return {"run": {"name": "x", "dir": str(tmp_path), "seed": 0, "resume": resume}, "data": {"path": dataset}}

    run.start_run(config("data/pusht.h5", resume=False), CPU)
    (tmp_path / "x" / "ckpt.pt").touch()

    assert run.check_resume(config("/mnt/pusht.lance"))
    with pytest.raises(ValueError, match=r"data\.path"):
        run.check_resume(config("data/reacher.lance"))


def test_a_new_run_in_a_directory_without_a_checkpoint_drops_the_media_left_there(tmp_path: pathlib.Path) -> None:
    config = {"run": {"name": "x", "dir": str(tmp_path), "seed": 0, "resume": True}}
    path = run.run_dir(config)
    path.mkdir()
    run.log_image(path, "masks", 3, torch.zeros(3, 2, 2))

    run.start_run(config, CPU)

    assert not (path / "media.jsonl").exists() and not (path / "media").exists()


def test_log_image_writes_a_png_that_decodes_to_the_image_and_an_index_line(tmp_path: pathlib.Path) -> None:
    image = torch.rand(3, 9, 12)

    run.log_image(tmp_path, "masks", 50, image, meta={"index": 4})
    run.log_image(tmp_path, "masks", 100, (image[:1] * 255).to(torch.uint8))

    first, second = read_jsonl(tmp_path / "media.jsonl")
    assert first == {
        "step": 50,
        "kind": "masks",
        "path": "media/masks/00000050.png",
        "meta": {"index": 4},
    }
    assert (second["step"], second["path"], second["meta"]) == (
        100,
        "media/masks/00000100.png",
        {},
    )
    decoded = decode_image(str(tmp_path / first["path"]))
    assert torch.equal(decoded, (image * 255).round().to(torch.uint8))
    assert decode_image(str(tmp_path / second["path"])).shape == (3, 9, 12)


def test_an_image_logged_again_replaces_its_index_line(tmp_path: pathlib.Path) -> None:
    image = torch.rand(3, 9, 12)

    run.log_image(tmp_path, "plan", 0, image, meta={"try": 1})
    run.log_image(tmp_path, "plan", 5, image)
    run.log_image(tmp_path, "plan", 0, image, meta={"try": 2})

    records = read_jsonl(tmp_path / "media.jsonl")
    assert [(record["step"], record["meta"]) for record in records] == [(5, {}), (0, {"try": 2})]


def test_write_result_leaves_only_the_whole_file(tmp_path: pathlib.Path) -> None:
    run.write_result({"accuracy": 0.5}, tmp_path / "nested" / "result.json")

    assert [file.name for file in (tmp_path / "nested").iterdir()] == ["result.json"]
    assert json.loads((tmp_path / "nested" / "result.json").read_text()) == {"accuracy": 0.5}


def test_media_with_another_channel_count_is_refused_before_anything_is_indexed(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="1 or 3 channels"):
        run.log_image(tmp_path, "masks", 0, torch.rand(4, 8, 8))

    assert not (tmp_path / "media.jsonl").exists()


def test_a_resume_on_another_device_amp_or_compile_warns_that_the_run_will_differ(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    started = runtime.Settings("bf16", True, False, 4, "highest")
    path = run.start_run(config_in(tmp_path), CPU, started)
    run.save_checkpoint(path, {"epoch": 0, "step": 1})

    run.start_run(config_in(tmp_path, "run.resume=true"), CPU, started)
    assert caplog.records == []

    run.start_run(config_in(tmp_path, "run.resume=true"), CPU, started._replace(amp="none", compile=False))
    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert record.getMessage() == (
        "run.resume=true continues on cpu with amp none, compile false, but the run started on cpu with amp bf16, "
        "compile true, so it will not end as an uninterrupted run would."
    )


def test_a_resume_may_change_the_device_workers_media_logging_and_knn_check_without_a_warning(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = run.start_run(config_in(tmp_path), CPU)
    run.save_checkpoint(path, {"epoch": 0, "step": 1})

    changed = ["runtime.device=mps", "runtime.amp=bf16", "runtime.compile=true", "logging.media_every=5"]
    changed += ["data.num_workers=3", "eval.knn_every=5"]
    run.start_run(config_in(tmp_path, "run.resume=true", *changed), CPU)

    assert caplog.records == []


def test_a_resumed_command_line_run_prints_its_resume_line_on_stdout(tmp_path: pathlib.Path) -> None:
    root = pathlib.Path(__file__).parent.parent
    command = [sys.executable, "-m", "tests.toy_method.train", "tests/toy_method/config.yaml", f"run.dir={tmp_path}"]

    subprocess.run(command, cwd=root, capture_output=True, text=True, check=True)
    resumed = subprocess.run([*command, "run.resume=true"], cwd=root, capture_output=True, text=True, check=True)

    resume_line = f"resuming {tmp_path / 'toy' / 'ckpt.pt'} after epoch 1, at step 16"
    saved_line = f"saved {tmp_path / 'toy' / 'ckpt.pt'}"
    assert resumed.stdout == f"{resume_line}\nalready finished, nothing to run\n{saved_line}\n"
    assert resumed.stderr == ""
