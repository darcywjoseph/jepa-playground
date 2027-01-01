"""The held-out video split, evaluation clips, and features and probes of V-JEPA and V-JEPA 2 runs on fake data."""

import pathlib
import shutil
import sys
from types import ModuleType
from typing import Any, cast

import pytest
import torch

from jepa_playground import encoder, run, training
from jepa_playground.data import video
from jepa_playground.eval import __main__ as eval_cli
from jepa_playground.eval import features
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa2 import train as vjepa2_train
from tests.conftest import read_jsonl, shipped_config
from tests.test_resume import vjepa2_overrides, vjepa_overrides
from tests.test_train_smoke import TINY_VIDEO_MODEL, VJEPA2_CONFIG, VJEPA_CONFIG, run_main

CPU = torch.device("cpu")
# classes of 1 to 12 videos, interleaved so no class sits in one block.
LABELS = torch.arange(12).repeat_interleave(torch.arange(1, 13))[torch.randperm(78, generator=torch.Generator())]
NAMES = [f"video_{index}" for index in range(78)]


def fake_split(split: str, test_fraction: float | None = 0.1, random_start: bool = False) -> video.VideoClips:
    """Fake 4-frame clips of 16 pixels, of 8-frame videos."""

    labelled = video.load_videos("kinetics400", "no-data", split, 4, 4, 16, test_fraction, (), random_start, fake=True)
    return cast(video.VideoClips, labelled.dataset)


def test_about_the_share_asked_for_is_held_out_and_nothing_at_a_share_of_zero() -> None:
    names = [f"video_{index}" for index in range(2000)]
    labels = torch.arange(2000) % 10
    splits = video.split_videos(names, labels, 0.25)

    assert 0.2 < float(splits["test"].float().mean()) < 0.3
    assert torch.equal(splits["train"], ~splits["test"])
    for nothing in (0, None):
        assert video.split_videos(names, labels, nothing)["train"].all()


@pytest.mark.parametrize("test_fraction", [0.6, 0.9])
def test_a_class_with_no_video_to_train_on_is_not_tested_on(test_fraction: float) -> None:
    splits = video.split_videos(NAMES, LABELS, test_fraction)

    assert splits["test"].any() and not (splits["train"] & splits["test"]).any()
    assert set(LABELS[splits["test"]].tolist()) <= set(LABELS[splits["train"]].tolist())
    # the one-video class and others are left out of both splits.
    assert not (splits["train"] | splits["test"]).all()


def test_no_video_changes_from_training_to_test_when_videos_are_added_in_any_order_under_any_seed() -> None:
    names = [f"video_{index}" for index in range(400)]
    labels = torch.arange(400) % 150
    kept = torch.randperm(400, generator=torch.Generator().manual_seed(0))[:100].tolist()
    torch.manual_seed(0)
    few = video.split_videos([names[index] for index in kept], labels[kept], 0.25)
    torch.manual_seed(1)  # as another run.seed would
    every = video.split_videos(names, labels, 0.25)

    assert few["test"].any() and not (few["train"] | few["test"]).all()
    for split in ("train", "test"):
        assert every[split][kept][few[split]].all()


def test_the_train_and_test_splits_part_the_videos_the_same_way_under_any_seed() -> None:
    every = fake_split("train", test_fraction=None).frames

    splits = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        splits.append([fake_split(split).frames for split in ("train", "test")])

    (train, test), (train_again, test_again) = splits
    assert (len(train), len(test)) == (33, 7)
    assert all(torch.equal(a, b) for a, b in zip(train + test, train_again + test_again, strict=True))
    found = [next(i for i, video_frames in enumerate(every) if torch.equal(video_frames, f)) for f in train + test]
    assert sorted(found) == list(range(40))


def test_clips_are_centred_unless_asked_to_start_anywhere() -> None:
    plain = fake_split("test")
    shifted = fake_split("test", random_start=True)
    mean, std = torch.tensor(video.IMAGENET_MEAN), torch.tensor(video.IMAGENET_STD)
    # fake videos are 8 frames long, so the centre 4 start at frame 2.
    centre = ((plain.frames[0][2:6] / 255 - mean) / std).permute(3, 0, 1, 2)

    clips, shifted_clips = [], []
    for seed in range(8):
        torch.manual_seed(seed)
        clips.append(plain[0][0])
        shifted_clips.append(shifted[0][0])

    assert all(torch.allclose(clip, centre, atol=1e-6) for clip in clips)
    assert any(not torch.equal(clip, shifted_clips[0]) for clip in shifted_clips)


def test_training_with_no_augmentations_still_starts_clips_anywhere(tmp_path: pathlib.Path) -> None:
    config = shipped_config(VJEPA_CONFIG, vjepa_overrides(tmp_path))
    config["data"]["augmentations"] = {}

    training_clips = vjepa_train.build(config, CPU)[2].dataset
    evaluation_clips = vjepa_train.load_split(config, "train").dataset

    clips = []
    for seed in range(8):
        torch.manual_seed(seed)
        clips.append(training_clips[0][0])
    assert any(not torch.equal(clip, clips[0]) for clip in clips)
    assert torch.equal(evaluation_clips[0][0], evaluation_clips[0][0])


@pytest.fixture(scope="module", params=["vjepa", "vjepa2"])
def video_run(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """A tiny run of each video variant on fake data, one step per phase, with both online checks on."""

    tmp_path = tmp_path_factory.mktemp(request.param)
    module, config, overrides = {
        "vjepa": (vjepa_train, VJEPA_CONFIG, vjepa_overrides(tmp_path)),
        "vjepa2": (vjepa2_train, VJEPA2_CONFIG, vjepa2_overrides(tmp_path)),
    }[request.param]
    one_step = (
        ["optimization.max_steps=1"]
        if request.param == "vjepa"
        else [f"phases.{phase}.max_steps=1" for phase in ("pretrain", "cooldown")]
    )
    checks = ["eval.online_probe=true", "eval.knn_every=1"]
    with pytest.MonkeyPatch.context() as monkeypatch:
        run_main(monkeypatch, training.main, config, [*overrides, *one_step, *checks])
    return tmp_path / "runs" / ("vjepa_kinetics400" if request.param == "vjepa" else "vjepa2_kinetics400")


@pytest.fixture
def video_run_dir(video_run: pathlib.Path, tmp_path: pathlib.Path) -> pathlib.Path:
    """A copy of the video run that a test may change."""

    return shutil.copytree(video_run, tmp_path / video_run.name)


def test_a_video_run_logs_both_online_checks(video_run: pathlib.Path) -> None:
    records = read_jsonl(video_run / "metrics.jsonl")
    knn_records = [record for record in records if "knn_acc" in record]

    assert all(0 <= record["probe_acc"] <= 1 for record in records if "loss" in record)
    assert len(knn_records) == (1 if video_run.name.startswith("vjepa_") else 2)
    assert all(record.keys() - {"phase"} == {"step", "epoch", "knn_acc"} for record in knn_records)


def test_features_of_a_video_run_are_its_target_encoders_on_the_last_phases_clips(
    video_run_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frames_seen = []
    forward = encoder.VisionTransformer.forward

    def recording_forward(self: encoder.VisionTransformer, x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        frames_seen.append(x.shape[2])
        return forward(self, x, *args, **kwargs)

    monkeypatch.setattr(encoder.VisionTransformer, "forward", recording_forward)
    (train, train_labels), _ = features.run_features(video_run_dir, "train", CPU)
    (test, _), _ = features.run_features(video_run_dir, "test", CPU)

    assert train.shape == (33, TINY_VIDEO_MODEL["embedding_dimension"]) and test.shape[0] == 7
    assert train_labels.shape == (33,)
    # V-JEPA trains on 4-frame clips; V-JEPA 2 cools down on 8-frame clips, as ckpt.pt was saved.
    assert set(frames_seen) == {4 if video_run_dir.name.startswith("vjepa_") else 8}


def test_the_eval_command_probes_a_video_run(
    video_run_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["eval", str(video_run_dir), "--device", "cpu"])
    eval_cli.main()

    lines = capsys.readouterr().out.splitlines()
    assert lines[-2].startswith("knn: accuracy ") and lines[-1].startswith("linear: accuracy ")
    assert (video_run_dir / "result-knn.json").is_file() and (video_run_dir / "result-linear.json").is_file()


def test_the_eval_command_refuses_a_run_that_held_no_videos_out_in_one_line(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = shipped_config(VJEPA_CONFIG, [*vjepa_overrides(tmp_path), "data.test_fraction=0"])
    path = run.start_run(config, CPU)
    model = vjepa_train.build_model(config)
    run.save_checkpoint(path, {"model": model.state_dict(), "epoch": 0, "step": 1, "config": config})
    monkeypatch.setattr(sys, "argv", ["eval", str(path), "--device", "cpu"])

    with pytest.raises(SystemExit) as exit_info:
        eval_cli.main()

    assert exit_info.value.code == 2
    usage, error = capsys.readouterr().err.splitlines()
    assert (
        error
        == "eval: error: data.test_fraction is 0, so the run trained on every video and holds none out to test on."
    )


@pytest.mark.parametrize(("module", "config"), [(vjepa_train, VJEPA_CONFIG), (vjepa2_train, VJEPA2_CONFIG)])
def test_training_refuses_a_knn_check_without_held_out_videos_before_starting_a_run(
    module: ModuleType,
    config: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    overrides = [f"run.dir={tmp_path}", "data.test_fraction=0", "eval.knn_every=1"]
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, training.main, config, overrides)

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.endswith(
        "\nmain: error: eval.knn_every tests on held-out videos, but data.test_fraction is 0.\n"
    )
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(("encoder", "predictor"), [("vit", "transformer_rope"), ("vit_rope", "transformer")])
def test_vjepa2_refuses_sin_cos_parts_when_the_phases_differ_in_length_before_starting_a_run(
    encoder: str,
    predictor: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    overrides = [
        f"run.dir={tmp_path}",
        f"model.encoder={encoder}",
        f"model.predictor={predictor}",
        "data.fake_data=true",
        "phases.pretrain.max_steps=0",
    ]
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, training.main, VJEPA2_CONFIG, overrides)

    assert exit_info.value.code == 2
    assert "Use vit_rope and transformer_rope" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())


def test_vjepa2_with_a_pretrain_checkpoint_checks_the_clip_length_of_the_cooldown_only(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    overrides = vjepa2_overrides(tmp_path)
    model = vjepa2_train.build(shipped_config(VJEPA2_CONFIG, overrides), CPU, "pretrain")[0]
    torch.save({"model": model.state_dict()}, tmp_path / "pretrain.pt")
    overrides += [f"pretrain_checkpoint={tmp_path}/pretrain.pt", "phases.pretrain.num_frames=15"]

    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, training.main, VJEPA2_CONFIG, [*overrides, "phases.cooldown.num_frames=7"])

    assert exit_info.value.code == 2
    assert "phases.cooldown.num_frames is 7, not a multiple" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()

    run_main(monkeypatch, training.main, VJEPA2_CONFIG, overrides)

    assert torch.load(run.run_dir(shipped_config(VJEPA2_CONFIG, overrides)) / "ckpt.pt")["phase"] == "cooldown"
