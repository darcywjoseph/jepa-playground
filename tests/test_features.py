"""Frozen features of an encoder, and of a run directory's target encoder with its cache."""

import pathlib

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from jepa_playground import encoder, run
from jepa_playground.config import load_config
from jepa_playground.eval import features
from jepa_playground.variants.ijepa import train as ijepa_train
from tests.conftest import TINY_IMAGE_MODEL, shipped_config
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


def test_features_stopped_while_their_cache_is_written_are_extracted_again(
    run_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save = torch.save

    def interrupted(state: object, file: str | pathlib.Path) -> None:
        pathlib.Path(file).write_bytes(b"half a cache")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", interrupted)
    with pytest.raises(KeyboardInterrupt):
        features.run_features(run_dir, "train", CPU)
    monkeypatch.setattr(torch, "save", save)

    assert features.run_features(run_dir, "train", CPU)[0][0].shape[0] == FAKE_IMAGES


def test_run_features_extracts_the_target_encoder_features_then_reads_them_from_the_cache(
    run_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (found, labels), _ = features.run_features(run_dir, "train", CPU)

    assert found.shape == (FAKE_IMAGES, TINY_IMAGE_MODEL["embedding_dimension"])
    assert labels.shape == (FAKE_IMAGES,)
    assert features.cache_path(run_dir, "train").is_file()

    forbid_encoding(monkeypatch)
    (cached, cached_labels), _ = features.run_features(run_dir, "train", CPU)

    assert torch.equal(cached, found) and torch.equal(cached_labels, labels)


@pytest.mark.parametrize("steps_later", [1, 0], ids=["a_later_step", "the_same_step"])
def test_run_features_extracts_again_after_another_checkpoint(run_dir: pathlib.Path, steps_later: int) -> None:
    (first, _), _ = features.run_features(run_dir, "test", CPU)
    checkpoint = torch.load(run_dir / "ckpt.pt")
    model = ijepa_train.build_model(checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    with torch.no_grad():
        model.get_parameter("target_encoder.norm.bias").add_(1.0)
    run.save_checkpoint(run_dir, {**checkpoint, "model": model.state_dict(), "step": checkpoint["step"] + steps_later})

    (second, _), _ = features.run_features(run_dir, "test", CPU)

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

    with pytest.raises(ValueError) as refusal:
        features.run_features(path)

    assert str(refusal.value) == (
        "variant 'vjepa2_ac' has no feature extraction: its data has no labelled splits. "
        "Evaluate it with one of: plan, rollout, state_probe, analysis, agreement."
    )
