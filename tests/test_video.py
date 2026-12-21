"""The held-out video split, evaluation clips, and features and probes of V-JEPA and V-JEPA 2 runs on fake data."""

import math
import pathlib
import shutil
import sys
from types import ModuleType
from typing import Any, cast

import pytest
import torch

from jepa_playground import encoder, run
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


def fake_split(split: str, test_fraction: float | None = 0.1, random_start: bool = False) -> video.VideoClips:
    """Fake 4-frame clips of 16 pixels, of 8-frame videos."""

    labelled = video.load_videos("kinetics400", "no-data", split, 4, 4, 16, test_fraction, (), random_start, fake=True)
    return cast(video.VideoClips, labelled.dataset)


def test_each_class_holds_out_its_share_rounded_down_or_up_and_never_its_only_video() -> None:
    test = video.held_out(LABELS, 0.25)

    for label in range(12):
        size, held = int((LABELS == label).sum()), int(test[LABELS == label].sum())
        assert held in {math.floor(0.25 * size), math.ceil(0.25 * size)} if size > 1 else held == 0
    # a quarter of 78 videos, less the one video of the one-video class if its turn came up.
    assert int(test.sum()) in {18, 19}
    assert not video.held_out(LABELS, 0).any() and not video.held_out(LABELS, None).any()


@pytest.mark.parametrize("test_fraction", [0.6, 0.9])
def test_every_class_keeps_a_video_to_train_on_however_large_the_share_held_out(test_fraction: float) -> None:
    pairs = torch.arange(4).repeat_interleave(2)
    for labels in (pairs, LABELS):
        test = video.held_out(labels, test_fraction)
        assert all((~test[labels == label]).any() for label in labels.unique())
    assert int(video.held_out(pairs, test_fraction).sum()) == 4


def test_the_held_out_videos_depend_on_the_labels_alone() -> None:
    torch.manual_seed(0)
    first = video.held_out(LABELS, 0.25)
    torch.manual_seed(1)  # as another run.seed would

    assert torch.equal(video.held_out(LABELS, 0.25), first)


def test_the_train_and_test_splits_part_the_videos_the_same_way_under_any_seed() -> None:
    every = fake_split("train", test_fraction=None).frames

    splits = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        splits.append([fake_split(split).frames for split in ("train", "test")])

    (train, test), (train_again, test_again) = splits
    assert (len(train), len(test)) == (18, 2)
    assert all(torch.equal(a, b) for a, b in zip(train + test, train_again + test_again, strict=True))
    found = [next(i for i, video_frames in enumerate(every) if torch.equal(video_frames, f)) for f in train + test]
    assert sorted(found) == list(range(20))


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
        run_main(monkeypatch, cast(ModuleType, module).main, config, [*overrides, *one_step, *checks])
    return tmp_path / "runs" / ("vjepa_kinetics400" if request.param == "vjepa" else "vjepa2_kinetics400")


@pytest.fixture
def video_run_dir(video_run: pathlib.Path, tmp_path: pathlib.Path) -> pathlib.Path:
    """A copy of the video run that a test may change."""

    return shutil.copytree(video_run, tmp_path / video_run.name)


def test_a_video_run_logs_both_online_checks(video_run: pathlib.Path) -> None:
    records = read_jsonl(video_run / "metrics.jsonl")
    knn_records = [record for record in records if "knn_acc" in record]

    assert all(0 <= record["probe_acc"] <= 1 for record in records if "knn_acc" not in record)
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
    train, train_labels = features.run_features(video_run_dir, "train", CPU)
    test, _ = features.run_features(video_run_dir, "test", CPU)

    assert train.shape == (18, TINY_VIDEO_MODEL["embedding_dimension"]) and test.shape[0] == 2
    assert train_labels.shape == (18,)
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
        run_main(monkeypatch, module.main, config, overrides)

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.endswith(
        "\nmain: error: eval.knn_every tests on held-out videos, but data.test_fraction is 0.\n"
    )
    assert not any(tmp_path.iterdir())


def test_vjepa2_refuses_a_warmup_in_the_cooldown_before_starting_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run_main(
            monkeypatch,
            vjepa2_train.main,
            VJEPA2_CONFIG,
            [f"run.dir={tmp_path}", "phases.cooldown.warmup_fraction=0.5"],
        )

    assert exit_info.value.code == 2
    assert "phases.cooldown.warmup_fraction is 0.5" in capsys.readouterr().err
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
        run_main(monkeypatch, vjepa2_train.main, VJEPA2_CONFIG, overrides)

    assert exit_info.value.code == 2
    assert "Use vit_rope and transformer_rope" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())
