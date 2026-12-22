"""Parts chosen by name: the registries, the prediction losses, and I-JEPA built from config names."""

import json
import pathlib
import re

import pytest
import torch

from jepa_playground import components, losses, run, training
from jepa_playground.variants.ijepa import train as ijepa_train
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa2 import train_ac
from tests.conftest import IJEPA_CONFIG, TINY_IMAGE_MODEL, as_overrides, shipped_config
from tests.test_bench import tiny_config
from tests.test_losses import ConstantEncoder, OffsetPredictor, tiny_ijepa
from tests.test_train_smoke import AC_CONFIG, VJEPA_CONFIG, run_main

CPU = torch.device("cpu")
# differences of 0.5 and 2.0
PREDICTION, TARGET = torch.tensor([[0.5, 2.0]]), torch.zeros(1, 2)


@pytest.mark.parametrize(("name", "expected"), [("smooth_l1", 0.8125), ("l1", 1.25), ("mse", 2.125)])
def test_a_prediction_loss_averages_its_error_over_every_element(name: str, expected: float) -> None:
    assert components.PREDICTION_LOSSES[name](PREDICTION, TARGET).item() == pytest.approx(expected)


def test_lookup_returns_the_part_and_refuses_an_unknown_name_with_the_key_and_the_known_names() -> None:
    assert components.lookup(components.PREDICTION_LOSSES, "mse", "loss.prediction") is losses.mse

    with pytest.raises(ValueError, match=r"^loss\.prediction is 'huber'; use one of: smooth_l1, l1, mse\.$"):
        components.lookup(components.PREDICTION_LOSSES, "huber", "loss.prediction")


@pytest.mark.parametrize(
    "key", ["model.encoder", "model.predictor", "loss.prediction", "loss.target", "loss.regularizer"]
)
def test_ijepa_is_not_built_from_a_part_that_is_not_registered(key: str) -> None:
    config = shipped_config(IJEPA_CONFIG, [f"{key}=mystery"])

    with pytest.raises(ValueError, match=f"^{re.escape(key)} is 'mystery'; use one of: "):
        ijepa_train.build_model(config)


@pytest.mark.parametrize("key", ["model.encoder", "model.predictor", "loss.prediction", "loss.target"])
def test_vjepa_is_not_built_from_a_part_that_is_not_registered(key: str) -> None:
    config = shipped_config(VJEPA_CONFIG, [f"{key}=mystery"])

    with pytest.raises(ValueError, match=f"^{re.escape(key)} is 'mystery'; use one of: "):
        vjepa_train.build_model(config)


def test_the_rope_parts_are_the_plain_ones_with_rotary_positions() -> None:
    vit = components.ENCODERS["vit_rope"](image_size=8, patch_size=4, embedding_dimension=24, depth=1, num_heads=2)
    plain = components.ENCODERS["vit"](image_size=8, patch_size=4, embedding_dimension=24, depth=1, num_heads=2)

    assert type(vit) is type(plain)
    assert vit.use_rope and not plain.use_rope
    assert "position_embedding" in plain.state_dict() and "position_embedding" not in vit.state_dict()


def test_ijepa_with_the_mse_loss_averages_squared_error() -> None:
    # offsets 0.5, 1.0, 1.5, 2.0 for tokens 0..3, each a target once: (0.25 + 1 + 2.25 + 4) / 4.
    model = tiny_ijepa(prediction_loss=losses.mse)
    model.add_module("target_encoder", ConstantEncoder(num_tokens=4))
    model.add_module("predictor", OffsetPredictor(torch.tensor([0.5, 1.0, 1.5, 2.0])))

    loss = model(torch.randn(2, 3, 8, 8), torch.tensor([[2], [1]]), [torch.tensor([[0, 1], [2, 3]])])["loss"]

    assert loss.item() == pytest.approx(1.875, rel=1e-4)


def tiny_overrides(tmp_path: pathlib.Path, loss: str) -> list[str]:
    return as_overrides(
        {
            "runtime": {"device": "cpu"},
            "data": {"data_dir": str(tmp_path / "no-data"), "batch_size": 4, "num_workers": 0, "fake_data": True},
            "model": TINY_IMAGE_MODEL,
            "loss": {"prediction": loss},
            "optimization": {"max_steps": 2},
            "run": {"dir": str(tmp_path / "runs")},
            "logging": {"log_every": 1},
        }
    )


def test_an_override_trains_ijepa_with_another_prediction_loss(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged = {}
    for loss in ("smooth_l1", "mse"):
        overrides = [*tiny_overrides(tmp_path, loss), f"run.name={loss}"]
        run_main(monkeypatch, training.main, IJEPA_CONFIG, overrides)
        metrics = run.run_dir(shipped_config(IJEPA_CONFIG, overrides)) / "metrics.jsonl"
        logged[loss] = json.loads(metrics.read_text().splitlines()[0])["loss"]

    # the first step starts from the same weights and batch, so only the loss function differs.
    assert logged["mse"] != logged["smooth_l1"]


def test_the_train_cli_refuses_an_unknown_part_before_starting_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, training.main, IJEPA_CONFIG, tiny_overrides(tmp_path, "huber"))

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.endswith(
        "\nmain: error: loss.prediction is 'huber'; use one of: smooth_l1, l1, mse.\n"
    )
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        (
            ["loss.target=stopgrad", "optimization.ema=[0.99,1.0]"],
            "optimization.ema is only used when loss.target is ema",
        ),
        (
            ["loss.regularizer_weight=0.1"],
            "loss.regularizer_weight is only used when loss.regularizer is sigreg or vicreg",
        ),
        (["loss.regularizer=vicreg", "loss.sigreg_projections=64"], "loss.sigreg_projections is only used when"),
    ],
)
def test_check_refuses_an_override_that_only_a_part_not_chosen_uses(overrides: list[str], error: str) -> None:
    config = {"loss": {"target": "ema", "regularizer": "none"}, "optimization": {}}
    for override in overrides:
        if override.startswith(("loss.target=", "loss.regularizer=")):
            key, value = override.split("=")
            config["loss"][key.split(".")[1]] = value

    with pytest.raises(ValueError, match=re.escape(error)):
        components.check(config, overrides)


@pytest.mark.parametrize("name", ["embedding_dimension", "predictor_dimension"])
def test_check_refuses_heads_that_do_not_divide_a_dimension_of_the_model(name: str) -> None:
    model = {"embedding_dimension": 192, "predictor_dimension": 96, "num_heads": 3}
    components.check({"model": model})

    with pytest.raises(ValueError, match=f"model.num_heads is 3, which does not divide model.{name}, 100."):
        components.check({"model": {**model, name: 100}})


def test_check_takes_an_override_the_chosen_part_uses_or_a_config_without_the_choice() -> None:
    config = {"loss": {"target": "ema", "regularizer": "sigreg"}}
    components.check(config, ["optimization.ema=[0.99,1.0]", "loss.regularizer_weight=0.1", "optimization.lr=1e-3"])
    components.check({"loss": {}}, ["optimization.ema=0.99"])


def test_the_train_cli_refuses_an_unused_setting_before_starting_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    overrides = [*tiny_overrides(tmp_path, "smooth_l1"), "loss.regularizer_weight=0.1"]
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, training.main, IJEPA_CONFIG, overrides)

    assert exit_info.value.code == 2
    assert (
        "main: error: loss.regularizer_weight is only used when loss.regularizer is sigreg or vicreg, and it is 'none'."
        in capsys.readouterr().err
    )
    assert not any(tmp_path.iterdir())


def test_vjepa2_ac_takes_its_encoder_and_prediction_loss_from_the_registries(tmp_path: pathlib.Path) -> None:
    config = tiny_config("vjepa2_ac", tmp_path)
    assert train_ac.build(config, CPU)[0].prediction_loss is losses.l1

    logged = {}
    for name in ("l1", "mse"):
        torch.manual_seed(0)
        model, _, loader = train_ac.build({**config, "loss": {**config["loss"], "prediction": name}}, CPU)
        logged[name] = train_ac.training_step(model, next(iter(loader)), 0)["loss"].item()
    assert logged["l1"] != logged["mse"]

    with pytest.raises(ValueError, match=r"^model\.encoder is 'mystery'; use one of: vit, vit_rope\.$"):
        train_ac.load_frozen_encoder(None, {**config["model"], "encoder": "mystery"})


def test_the_ac_cli_refuses_an_unknown_prediction_loss_before_starting_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        run_main(monkeypatch, training.main, AC_CONFIG, ["loss.prediction=huber", f"run.dir={tmp_path}"])

    assert "loss.prediction is 'huber'; use one of: smooth_l1, l1, mse." in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_vjepa2_ac_loads_the_encoder_of_a_run_that_kept_no_ema_copy(tmp_path: pathlib.Path) -> None:
    ac_model = tiny_config("vjepa2_ac", tmp_path)["model"]
    config = tiny_config("vjepa2", tmp_path)
    config = {**config, "loss": {**config["loss"], "target": "stopgrad"}}
    trained = vjepa_train.build_model({**config, "model": {**config["model"], "num_frames": 4}})
    torch.save({"model": trained.state_dict()}, tmp_path / "ckpt.pt")

    vit = train_ac.load_frozen_encoder(str(tmp_path / "ckpt.pt"), ac_model)

    expected = trained.context_encoder.state_dict()
    assert all(torch.equal(value, expected[key]) for key, value in vit.state_dict().items())
    assert not any(parameter.requires_grad for parameter in vit.parameters())
