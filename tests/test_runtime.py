"""Tests for the speed settings: fallbacks, autocast, compile, the thread cap and the CUDA paths."""

import json
import pathlib
import sys
from collections.abc import Iterator
from typing import Any

import pytest
import torch

from jepa_playground import bench, ema, run, runtime
from jepa_playground.variants.ijepa import train as ijepa_train
from jepa_playground.variants.ijepa.model import IJEPA
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa2 import train as vjepa2_train
from jepa_playground.variants.vjepa2 import train_ac
from tests.test_bench import tiny_config

CPU = torch.device("cpu")
REQUESTED = {"device": "auto", "amp": "bf16", "compile": True}
BF16 = runtime.Settings("bf16", False, False, 1, "highest")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU (CUDA)")
mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple-silicon GPU (MPS)")


@pytest.fixture(autouse=True)
def keep_threads() -> Iterator[None]:
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


def bf16_losses(device: torch.device, tmp_path: pathlib.Path) -> dict[str, torch.Tensor]:
    """Each variant's training loss on one fake batch of a tiny model, computed under bf16 autocast on device."""

    losses = {}
    for variant, build in (("ijepa", ijepa_train.build), ("vjepa", vjepa_train.build)):
        model, _, loader, _ = build(tiny_config(variant, tmp_path), device)
        (inputs, _, context, targets), _ = bench.fixed_batch(loader)
        context = context.to(device) if variant == "ijepa" else [c.to(device) for c in context]
        with runtime.autocast(device, BF16):
            losses[variant] = model(inputs.to(device), context, [t.to(device) for t in targets])

    model, _, loader, _ = vjepa2_train.build(tiny_config("vjepa2", tmp_path), "pretrain", device)
    (videos, _, context, targets), _ = bench.fixed_batch(loader)
    with runtime.autocast(device, BF16):
        losses["vjepa2"] = model(videos.to(device), [c.to(device) for c in context], [t.to(device) for t in targets])

    config = tiny_config("vjepa2_ac", tmp_path)
    auto_steps = config["loss"]["auto_steps"]
    vit, predictor, _, loader = train_ac.build(config, device)
    (frames, states, actions), _ = bench.fixed_batch(loader)
    with runtime.autocast(device, BF16):
        z = train_ac.encode_frames(vit, frames.to(device))
        teacher, rollout = train_ac.ac_loss(predictor, z, actions.to(device), states.to(device), auto_steps)
    losses["vjepa2_ac teacher"], losses["vjepa2_ac rollout"] = teacher, rollout
    return losses


def test_amp_on_cpu_falls_back_to_float32_with_one_line(capsys: pytest.CaptureFixture[str]) -> None:
    settings = runtime.setup(CPU, {**REQUESTED, "compile": False})

    assert settings.amp == "none"
    assert capsys.readouterr().out.splitlines() == ["runtime.amp=bf16 is not supported on cpu; training in float32."]


def test_compile_that_fails_on_the_device_falls_back_with_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("no compiler\nsecond line")

    monkeypatch.setattr(torch.nn.Module, "compile", broken)

    settings = runtime.setup(CPU, {**REQUESTED, "amp": "none"})

    assert settings.compile is False
    assert capsys.readouterr().out.splitlines() == [
        "runtime.compile=true does not work on cpu (RuntimeError: no compiler); training uncompiled."
    ]


def test_an_unknown_amp_names_the_config_key() -> None:
    with pytest.raises(ValueError, match="runtime.amp"):
        runtime.setup(CPU, {**REQUESTED, "amp": "fp16"})


def test_the_settings_in_effect_are_recorded_in_meta_json(tmp_path: pathlib.Path) -> None:
    config = tiny_config("ijepa", tmp_path / "no-data")
    settings = runtime.setup(CPU, config["runtime"])

    path = run.start_run(config, CPU, settings)

    assert json.loads((path / "meta.json").read_text())["runtime"] == {
        "amp": "none",
        "compile": False,
        "fused_adamw": False,
        "threads": torch.get_num_threads(),
        "matmul_precision": "highest",
    }


def test_autocast_for_none_changes_nothing() -> None:
    torch.manual_seed(0)
    layer, x = torch.nn.Linear(4, 4), torch.randn(2, 4)
    settings = runtime.Settings("none", False, False, 1, "highest")

    with runtime.autocast(CPU, settings):
        assert not torch.is_autocast_enabled("cpu")
        inside = layer(x)

    assert inside.dtype == torch.float32 and torch.equal(inside, layer(x))


@mps
def test_every_loss_is_float32_under_bf16_on_mps(tmp_path: pathlib.Path) -> None:
    for name, loss in bf16_losses(torch.device("mps"), tmp_path).items():
        assert loss.dtype == torch.float32, name


def test_allowed_cores_is_capped_by_a_cgroup_v2_quota(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    monkeypatch.setattr("os.sched_getaffinity", lambda pid: set(range(64)), raising=False)
    (tmp_path / "cpu.max").write_text("800000 100000\n")
    assert runtime.allowed_cores(tmp_path) == 8

    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert runtime.allowed_cores(tmp_path) == 64


def test_allowed_cores_is_capped_by_a_cgroup_v1_quota(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    monkeypatch.setattr("os.sched_getaffinity", lambda pid: set(range(64)), raising=False)
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    (tmp_path / "cpu" / "cpu.cfs_quota_us").write_text("400000\n")
    assert runtime.allowed_cores(tmp_path) == 4

    (tmp_path / "cpu" / "cpu.cfs_quota_us").write_text("-1\n")
    assert runtime.allowed_cores(tmp_path) == 64


def test_setup_caps_the_threads_at_the_allowed_cores(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.set_num_threads(4)
    monkeypatch.setattr(runtime, "allowed_cores", lambda: 2)

    settings = runtime.setup(CPU, {**REQUESTED, "amp": "none", "compile": False})

    assert torch.get_num_threads() == settings.threads == 2


def test_a_compiled_model_keeps_its_checkpoint_keys_hooks_and_ema() -> None:
    torch.manual_seed(0)
    model, eager = (IJEPA(embedding_dimension=16, depth=1, num_heads=2, predictor_depth=1) for _ in range(2))
    keys = list(model.state_dict())
    outputs: list[torch.Tensor] = []
    model.target_encoder.register_forward_hook(lambda module, inputs, output: outputs.append(output))
    runtime.compile_modules(runtime.Settings("none", True, False, 1, "highest"), *model.children())
    images = torch.randn(2, 3, 32, 32)

    assert list(model.state_dict()) == keys
    eager.load_state_dict(model.state_dict())
    with torch.no_grad():
        model.target_encoder(images)
        assert len(outputs) == 1 and torch.allclose(outputs[0], eager.target_encoder(images), atol=1e-5)

        ema.ema_update(model.target_encoder, model.context_encoder, 0.0)
        ema.ema_update(eager.target_encoder, eager.context_encoder, 0.0)
        assert torch.allclose(model.target_encoder(images), eager.target_encoder(images), atol=1e-5)

    model.load_state_dict(eager.state_dict())
    assert all(torch.equal(value, eager.state_dict()[key]) for key, value in model.state_dict().items())


@cuda
def test_cuda_uses_tf32_fused_adamw_and_float32_losses_under_bf16(tmp_path: pathlib.Path) -> None:
    device = torch.device("cuda")

    settings = runtime.setup(device, {**REQUESTED, "compile": False})

    assert settings == runtime.Settings("bf16", False, True, torch.get_num_threads(), "high")
    _, optimizer, _, _ = ijepa_train.build(tiny_config("ijepa", tmp_path), device)
    assert all(group["fused"] for group in optimizer.param_groups)
    with runtime.autocast(device, settings):
        assert torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
    for name, loss in bf16_losses(device, tmp_path).items():
        assert loss.dtype == torch.float32, name


@cuda
def test_cuda_can_compile_an_encoder() -> None:
    assert runtime.setup(torch.device("cuda"), {**REQUESTED, "amp": "none"}).compile


@pytest.mark.parametrize(
    "script, config",
    [
        (ijepa_train, "ijepa/configs/cifar10_IJEPA.yaml"),
        (vjepa_train, "vjepa/configs/kinetics400_VJEPA.yaml"),
        (vjepa2_train, "vjepa2/configs/kinetics400_VJEPA2.yaml"),
        (train_ac, "vjepa2/configs/toy_VJEPA2_AC.yaml"),
    ],
)
def test_every_train_script_refuses_an_unknown_amp_in_one_line(
    script: Any,
    config: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = pathlib.Path(run.PACKAGE_DIR) / "variants" / config
    monkeypatch.setattr(sys, "argv", ["train", str(path), "runtime.amp=fp8", f"run.dir={tmp_path}"])

    with pytest.raises(SystemExit) as exit_info:
        script.main()

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.endswith("error: runtime.amp is 'fp8'. Set it to none or bf16.\n")
    assert list(tmp_path.iterdir()) == []
