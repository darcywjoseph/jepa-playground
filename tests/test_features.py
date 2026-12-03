"""Frozen features of an encoder, and of a run directory's target encoder with its cache."""

import pathlib
import re
import shutil
import sys

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from jepa_playground import encoder, run
from jepa_playground.config import load_config
from jepa_playground.eval import features
from jepa_playground.variants.ijepa import train as ijepa_train
from jepa_playground.variants.ijepa.model import IJEPA
from tests.test_train_smoke import IJEPA_CONFIG, TINY_IMAGE_MODEL, VJEPA_CONFIG, as_overrides, shipped_config

CPU = torch.device("cpu")
FAKE_IMAGES = 512


class TokenEncoder(nn.Module):
    """Maps [B, N, 3] inputs to [B, N, 4] tokens."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(3, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def test_extract_features_mean_pools_every_input_in_order_and_restores_the_mode() -> None:
    inputs, labels = torch.randn(10, 5, 3), torch.arange(10)
    model = TokenEncoder().train()

    found, found_labels = features.extract_features(model, DataLoader(TensorDataset(inputs, labels), batch_size=4), CPU)

    assert found.shape == (10, 4) and found.dtype == torch.float32
    assert torch.equal(found_labels, labels)
    with torch.no_grad():
        assert torch.allclose(found, model(inputs).mean(dim=1))
    assert not found.requires_grad
    assert model.training


def test_extract_features_leaves_an_encoder_in_eval_mode_in_eval_mode() -> None:
    model = TokenEncoder().eval()
    features.extract_features(model, DataLoader(TensorDataset(torch.randn(2, 5, 3), torch.arange(2))), CPU)
    assert not model.training


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """A tiny I-JEPA run on fake data, trained for one step."""

    tmp_path = tmp_path_factory.mktemp("ijepa")
    config = shipped_config(
        IJEPA_CONFIG,
        as_overrides(
            {
                "runtime": {"device": "cpu"},
                "data": {"data_dir": str(tmp_path / "no-data"), "batch_size": 128, "num_workers": 0, "fake_data": True},
                "model": TINY_IMAGE_MODEL,
                "optimization": {"max_steps": 1},
                "run": {"dir": str(tmp_path / "runs")},
            }
        ),
    )
    ijepa_train.train(config)
    return run.run_dir(config)


@pytest.fixture
def run_dir(trained_run: pathlib.Path, tmp_path: pathlib.Path) -> pathlib.Path:
    """A copy of the trained run that a test may change."""

    return shutil.copytree(trained_run, tmp_path / trained_run.name)


def forbid_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(encoder.VisionTransformer, "forward", lambda *args: pytest.fail("the encoder ran"))


def test_run_features_extracts_the_target_encoder_features_then_reads_them_from_the_cache(
    run_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found, labels = features.run_features(run_dir, "train", CPU)

    assert found.shape == (FAKE_IMAGES, TINY_IMAGE_MODEL["embedding_dimension"])
    assert labels.shape == (FAKE_IMAGES,)
    assert features.cache_path(run_dir, "train").is_file()

    forbid_encoding(monkeypatch)
    cached, cached_labels = features.run_features(run_dir, "train", CPU)

    assert torch.equal(cached, found) and torch.equal(cached_labels, labels)


def test_run_features_extracts_again_after_a_newer_checkpoint(run_dir: pathlib.Path) -> None:
    first, _ = features.run_features(run_dir, "test", CPU)
    checkpoint = torch.load(run_dir / "ckpt.pt")
    model = IJEPA(**checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["model"])
    with torch.no_grad():
        model.target_encoder.norm.bias.add_(1.0)
    run.save_checkpoint(run_dir, {**checkpoint, "model": model.state_dict(), "step": checkpoint["step"] + 1})

    second, _ = features.run_features(run_dir, "test", CPU)

    assert not torch.equal(second, first)
    assert torch.equal(torch.load(features.cache_path(run_dir, "test"))["features"], second)


def test_a_run_with_cached_features_still_resumes(run_dir: pathlib.Path) -> None:
    features.run_features(run_dir, "test", CPU)
    metrics = (run_dir / "metrics.jsonl").read_text()
    config = load_config(str(run_dir / "config.yaml"), [f"run.dir={run_dir.parent}", "run.resume=true"])

    run.start_run(config, CPU)

    assert (run_dir / "metrics.jsonl").read_text() == metrics


def test_run_features_refuses_a_video_run_in_one_line(tmp_path: pathlib.Path) -> None:
    path = run.start_run(shipped_config(VJEPA_CONFIG, [f"run.dir={tmp_path}"]), CPU)

    with pytest.raises(ValueError, match=r"^variant 'vjepa' has no feature extraction yet; supported: ijepa\.$"):
        features.run_features(path)


def run_cli(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["features", *args])
    features.main()


def test_cli_prints_the_shape_cache_and_diagnostics(
    run_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_cli(monkeypatch, str(run_dir), "--split", "test", "--device", "cpu")

    pattern = (
        rf"^wrote {re.escape(str(run_dir / 'features-test.pt'))}: features \[512, 16\], "
        r"std \S+ \(min \S+\), effective rank \S+\n$"
    )
    assert re.match(pattern, capsys.readouterr().out)


def test_cli_exits_with_one_line_for_a_video_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = run.start_run(shipped_config(VJEPA_CONFIG, [f"run.dir={tmp_path}"]), CPU)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, str(path), "--device", "cpu")

    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("usage: features")
    assert err.endswith("\nfeatures: error: variant 'vjepa' has no feature extraction yet; supported: ijepa.\n")


def test_cli_extracts_from_a_checkpoint_outside_a_run_directory_without_caching(
    run_dir: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    checkpoint = shutil.move(run_dir / "ckpt.pt", tmp_path / "loose.pt")
    config = shutil.move(run_dir / "config.yaml", tmp_path / "loose.yaml")

    run_cli(monkeypatch, "--checkpoint", str(checkpoint), "--config", str(config), "--split", "test", "--device", "cpu")

    pattern = rf"^{re.escape(str(checkpoint))}: features \[512, 16\], std \S+ \(min \S+\), effective rank \S+\n$"
    assert re.match(pattern, capsys.readouterr().out)
    assert sorted(file.name for file in tmp_path.iterdir() if file.is_file()) == ["loose.pt", "loose.yaml"]


@pytest.mark.parametrize(
    "args", [[], ["some_run", "--checkpoint", "a.pt", "--config", "a.yaml"], ["--checkpoint", "a.pt"]]
)
def test_cli_needs_a_run_directory_or_a_checkpoint_with_its_config(
    args: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, *args)

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.endswith("error: give a run directory, or --checkpoint with --config.\n")
