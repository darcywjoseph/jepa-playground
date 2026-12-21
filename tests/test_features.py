"""Frozen features of an encoder, and of a run directory's target encoder with its cache."""

import pathlib
import re
import shutil

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from jepa_playground import encoder, run
from jepa_playground.config import load_config
from jepa_playground.eval import features
from jepa_playground.variants.ijepa import train as ijepa_train
from tests.conftest import TINY_IMAGE_MODEL, run_cli, shipped_config
from tests.test_train_smoke import AC_CONFIG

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


@pytest.mark.parametrize("steps_later", [1, 0], ids=["a_later_step", "the_same_step"])
def test_run_features_extracts_again_after_another_checkpoint(run_dir: pathlib.Path, steps_later: int) -> None:
    first, _ = features.run_features(run_dir, "test", CPU)
    checkpoint = torch.load(run_dir / "ckpt.pt")
    model = ijepa_train.build_model(checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    with torch.no_grad():
        model.get_parameter("target_encoder.norm.bias").add_(1.0)
    run.save_checkpoint(run_dir, {**checkpoint, "model": model.state_dict(), "step": checkpoint["step"] + steps_later})

    second, _ = features.run_features(run_dir, "test", CPU)

    assert not torch.equal(second, first)
    assert torch.equal(torch.load(features.cache_path(run_dir, "test"))["features"], second)


def test_a_run_with_cached_features_still_resumes(run_dir: pathlib.Path) -> None:
    features.run_features(run_dir, "test", CPU)
    metrics = (run_dir / "metrics.jsonl").read_text()
    config = load_config(str(run_dir / "config.yaml"), [f"run.dir={run_dir.parent}", "run.resume=true"])

    run.start_run(config, CPU)

    assert (run_dir / "metrics.jsonl").read_text() == metrics


def action_conditioned_run(tmp_path: pathlib.Path) -> pathlib.Path:
    """A V-JEPA 2-AC run directory with a checkpoint that holds no weights."""

    path = run.start_run(shipped_config(AC_CONFIG, [f"run.dir={tmp_path}"]), CPU)
    run.save_checkpoint(path, {"epoch": 0, "step": 0})
    return path


def test_run_features_refuses_an_action_conditioned_run_in_one_line(tmp_path: pathlib.Path) -> None:
    path = action_conditioned_run(tmp_path)

    with pytest.raises(
        ValueError, match=r"^variant 'vjepa2_ac' has no feature extraction: its data has no labelled splits\.$"
    ):
        features.run_features(path)


def test_cli_prints_the_shape_cache_and_diagnostics(
    run_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_cli(monkeypatch, features.main, str(run_dir), "--split", "test", "--device", "cpu")

    pattern = (
        rf"^wrote {re.escape(str(run_dir / 'features-test.pt'))}: features \[512, 16\], "
        r"std \S+ \(min \S+\), effective rank \S+\n$"
    )
    assert re.match(pattern, capsys.readouterr().out)


def test_cli_exits_with_one_line_for_an_action_conditioned_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = action_conditioned_run(tmp_path)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, features.main, str(path), "--device", "cpu")

    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("usage: main")
    assert err.endswith(
        "\nmain: error: variant 'vjepa2_ac' has no feature extraction: its data has no labelled splits.\n"
    )


def test_cli_extracts_from_a_checkpoint_outside_a_run_directory_without_caching(
    run_dir: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    checkpoint = shutil.move(run_dir / "ckpt.pt", tmp_path / "loose.pt")
    config = shutil.move(run_dir / "config.yaml", tmp_path / "loose.yaml")

    argv = ["--checkpoint", str(checkpoint), "--config", str(config), "--split", "test", "--device", "cpu"]
    run_cli(monkeypatch, features.main, *argv)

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
        run_cli(monkeypatch, features.main, *args)

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.endswith("error: give a run directory, or --checkpoint with --config.\n")
