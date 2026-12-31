"""The config of a method of your own, and the settings that parts of your own take from it."""

import inspect
import json
import pathlib
from typing import Any, Literal, Optional, cast

import pytest
import torch
import yaml

from jepa_playground import cli, components, new, training
from jepa_playground.config import load_config
from jepa_playground.encoder import VisionTransformer
from jepa_playground.example import train as example
from jepa_playground.predictor import TransformerPredictor
from jepa_playground.projector import MLPProjector
from tests.conftest import IJEPA_CONFIG, TINY_IMAGE_MODEL, VARIANTS
from tests.test_own_regularizer import (  # noqa: F401
    command_line,
    hinge_std,
    logged,
    refusal,
    saved,
    tiny,
)
from tests.test_sweep import in_process  # noqa: F401


class Gated(TransformerPredictor):
    """The transformer predictor with its output scaled by gate."""

    def __init__(self, gate: float = 1.0, **settings: Any) -> None:
        super().__init__(**settings)
        self.gate = gate

    def forward(self, *inputs: Any, **named: Any) -> torch.Tensor:
        return self.gate * super().forward(*inputs, **named)


@pytest.fixture(autouse=True)
def gated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(components.PREDICTORS, "gated", Gated)


def write(name: str, **sections: dict[str, Any]) -> str:
    """Writes the example's config, set to one step on fake data, with sections on top, and returns its path."""

    config = yaml.safe_load((new.EXAMPLE / "config.yaml").read_text())
    assert config["data"]["fake_data"] is True
    config["runtime"]["device"] = "cpu"
    config["model"].update(TINY_IMAGE_MODEL)
    config["optimization"]["max_steps"] = 1
    config["logging"]["log_every"] = 1
    config["loss"]["regularizer"] = "hinge_std"
    config["model"]["predictor"] = "gated"
    for section, values in sections.items():
        config[section] = {**config.get(section, {}), **values}
    pathlib.Path(name).write_text(yaml.safe_dump(config, sort_keys=False))
    return name


def write_grid(**settings: list[Any]) -> str:
    grid = {"config": "mine.yaml", "settings": settings, "seeds": [0]}
    pathlib.Path("grid.yaml").write_text(yaml.safe_dump(grid))
    return "grid.yaml"


def test_a_method_of_your_own_may_have_a_key_that_starts_with_the_name_of_its_regulariser() -> None:
    cli.main(["train", write("mine.yaml", loss={"regularizer": "sigreg", "sigreg_every": 4})])

    assert saved("example_fake")["sigreg_every"] == 4


@pytest.mark.usefixtures("in_process")
def test_a_setting_of_a_part_takes_the_type_of_its_default(capsys: pytest.CaptureFixture[str]) -> None:
    for section, key in (("loss", "hinge_std_margin"), ("model", "predictor_gate")):
        path = write("mine.yaml", **{section: {key: "abc"}})
        assert refusal(capsys, "train", path).endswith(
            f"error: mine.yaml: {section}.{key} takes float, so it cannot be set to 'abc' (str)."
        )

    path = write("mine.yaml", loss={"hinge_std_margin": 3}, model={"predictor_gate": 2})
    config = load_config(path)
    assert [type(value) for value in (config["loss"]["hinge_std_margin"], config["model"]["predictor_gate"])] == [
        float,
        float,
    ]
    cli.main(["train", path, "loss.hinge_std_margin=0.5", "model.predictor_gate=0.5", "run.name=typed"])
    cli.main(["sweep", write_grid(**{"loss.hinge_std_margin": [0.5, 3], "model.predictor_gate": [0.5]})])

    assert saved("typed")["hinge_std_margin"] == 0.5
    assert logged("typed") == logged("example_fake_hinge_std_margin=0.5_s0")
    assert saved("example_fake_hinge_std_margin=3.0_s0")["hinge_std_margin"] == 3.0


@pytest.mark.parametrize("section", ["loss", "model"])
def test_a_number_in_place_of_a_section_of_a_shipped_method_is_refused_in_one_line(
    section: str, capsys: pytest.CaptureFixture[str]
) -> None:
    config = yaml.safe_load((VARIANTS / IJEPA_CONFIG).read_text())
    config["data"]["fake_data"] = True
    config["optimization"]["max_steps"] = 1
    pathlib.Path("mine.yaml").write_text(yaml.safe_dump({**config, section: 1}))

    error = refusal(capsys, "train", "mine.yaml")

    assert f"error: mine.yaml does not fit jepa_playground/variants/{IJEPA_CONFIG}" in error
    assert f"{section} is {{" in error
    assert error.endswith("so it cannot be set to 1 (int).")


def test_a_whole_number_default_of_a_float_argument_is_saved_as_a_float(monkeypatch: pytest.MonkeyPatch) -> None:
    def annotated(embeddings: torch.Tensor, step: int, margin: float = 1) -> torch.Tensor:
        return hinge_std(embeddings, step, margin)

    monkeypatch.setitem(components.REGULARIZERS, "annotated", annotated)
    command = ["train", write("mine.yaml", loss={"regularizer": "annotated"})]

    cli.main([*command, "run.name=default"])
    cli.main([*command, "loss.annotated_margin=1", "run.name=typed"])

    assert [repr(saved(name)["annotated_margin"]) for name in ("default", "typed")] == ["1.0", "1.0"]


@pytest.mark.parametrize("annotation", [float, "float"])
def test_a_setting_without_a_default_takes_the_type_the_argument_declares(
    annotation: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def scaled(embeddings: torch.Tensor, step: int, scale: float) -> torch.Tensor:
        return scale * hinge_std(embeddings, step)

    scaled.__annotations__["scale"] = annotation
    assert inspect.signature(scaled).parameters["scale"].annotation == annotation
    monkeypatch.setitem(components.REGULARIZERS, "scaled", scaled)
    path, overrides = tiny("ijepa")
    command = ["train", path, *overrides, "loss.regularizer=scaled"]

    error = "loss.scaled_scale takes float, so it cannot be set to "
    assert error + "'abc' (str)." in refusal(capsys, *command, "loss.scaled_scale=abc")
    assert error + "None (NoneType)." in refusal(capsys, *command, "loss.scaled_scale=null")
    written = write("mine.yaml", loss={"regularizer": "scaled", "scaled_scale": "abc"})
    assert error + "'abc' (str)." in refusal(capsys, "train", written)

    cli.main(["train", write("mine.yaml", loss={"regularizer": "scaled", "scaled_scale": 2}), "loss.scaled_scale=0.5"])
    assert saved("example_fake")["scaled_scale"] == 0.5


@pytest.mark.parametrize(
    ("annotation", "default", "value"),
    [
        (int | float, 1, 0.5),
        (Any, 1, 0.5),
        (str | float, "auto", 0.5),
        (float | str, 1.0, "abc"),
        (Any, 1.0, "abc"),
        (Literal[1, "abc"], 1, "abc"),
        (tuple[float, ...], (1, 2), [0.5]),
        (int | tuple[int, ...], (1, 2), 1),
        ("Union[float, None]", 1.0, None),
        (inspect.Parameter.empty, 1, 0.5),
        (inspect.Parameter.empty, (1, 2), [0.5, "abc", 3]),
    ],
)
def test_a_setting_takes_a_value_its_annotation_may_allow_as_written(
    annotation: Any, default: Any, value: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def free(embeddings: torch.Tensor, step: int, margin=default) -> torch.Tensor:  # type: ignore[no-untyped-def]
        return hinge_std(embeddings, step)

    if annotation is not inspect.Parameter.empty:
        free.__annotations__["margin"] = annotation
    monkeypatch.setitem(components.REGULARIZERS, "free", free)

    path = write("mine.yaml", loss={"regularizer": "free", "free_margin": value})
    unset = write("unset.yaml", loss={"regularizer": "free"})
    typed = load_config(unset, [f"loss.free_margin={json.dumps(value)}"])

    assert repr(load_config(path)["loss"]["free_margin"]) == repr(typed["loss"]["free_margin"]) == repr(value)


def test_a_copied_config_of_a_shipped_method_may_set_a_setting_to_null(monkeypatch: pytest.MonkeyPatch) -> None:
    def capped(embeddings: torch.Tensor, step: int, margin: float | None = 1.0) -> torch.Tensor:
        return hinge_std(embeddings, step, margin or 1.0)

    monkeypatch.setitem(components.REGULARIZERS, "capped", capped)
    path, overrides = tiny("ijepa")
    copied = load_config(path, [*overrides, "loss.regularizer=capped"])
    copied["loss"]["capped_margin"] = None
    pathlib.Path("mine.yaml").write_text(yaml.safe_dump(copied, sort_keys=False))

    assert load_config("mine.yaml")["loss"]["capped_margin"] is None


def test_a_setting_two_predictors_share_takes_the_type_of_the_chosen_one(monkeypatch: pytest.MonkeyPatch) -> None:
    class Fraction(Gated):
        def __init__(self, dropin: float = 0.1, **settings: Any) -> None:
            super().__init__(**settings)

    class Whole(Gated):
        def __init__(self, dropin: int = 0, **settings: Any) -> None:
            super().__init__(**settings)

    monkeypatch.setitem(components.PREDICTORS, "fraction", Fraction)
    monkeypatch.setitem(components.PREDICTORS, "whole", Whole)
    path = write("mine.yaml", model={"predictor": "fraction", "predictor_dropin": 0.5})

    assert load_config(path, ["model.predictor_dropin=0.25"])["model"]["predictor_dropin"] == 0.25


@pytest.mark.usefixtures("in_process")
@pytest.mark.parametrize(
    ("annotation", "default"),
    [
        (float | None, 1.0),
        (Optional[float], 1),  # noqa: UP045
        ("float | None", 1.0),
        ("Optional[float]", None),
        (float, None),
    ],
)
def test_a_setting_that_may_be_none_takes_null_and_a_number(
    annotation: Any, default: float | None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def capped(embeddings: torch.Tensor, step: int, margin: Any = default) -> torch.Tensor:
        return hinge_std(embeddings, step, 1.0 if margin is None else margin)

    capped.__annotations__["margin"] = annotation
    monkeypatch.setitem(components.REGULARIZERS, "capped", capped)
    number = write("number.yaml", loss={"regularizer": "capped", "capped_margin": 3})
    null = write("mine.yaml", loss={"regularizer": "capped", "capped_margin": None})

    assert "so it cannot be set to 'abc' (str)." in refusal(capsys, "train", null, "loss.capped_margin=abc")
    cli.main(["train", null, "run.name=file"])
    cli.main(["train", number, "loss.capped_margin=null", "run.name=typed"])
    cli.main(["train", null, "loss.capped_margin=null", "loss.capped_margin=2", "run.name=back"])
    cli.main(["sweep", write_grid(**{"loss.capped_margin": [None, 0.5]})])
    shipped, overrides = tiny("ijepa")
    cli.main(["train", shipped, *overrides, "loss.regularizer=capped", "loss.capped_margin=null", "run.name=own"])

    runs = ("file", "typed", "example_fake_capped_margin=null_s0", "own")
    assert [saved(name)["capped_margin"] for name in runs] == [None] * 4
    assert repr(saved("back")["capped_margin"]) == "2.0"
    assert saved("example_fake_capped_margin=0.5_s0")["capped_margin"] == 0.5


def test_training_called_from_python_saves_the_defaults_of_the_parts() -> None:
    config = load_config(write("mine.yaml"))
    assert "hinge_std_margin" not in config["loss"]

    example.train(config)

    assert saved("example_fake")["hinge_std_margin"] == 1.0
    assert yaml.safe_load(pathlib.Path("runs/example_fake/config.yaml").read_text())["model"]["predictor_gate"] == 1.0


def register_scaled(monkeypatch: pytest.MonkeyPatch, chooser: str, name: str, default: Any) -> None:
    """Registers under chooser a part called name, which scales what it gives by its own argument gain."""

    class ScaledEncoder(VisionTransformer):
        def __init__(self, gain: float = default, **settings: Any) -> None:
            super().__init__(**settings)
            self.gain = gain

        def forward(self, x: torch.Tensor, keep_idx: torch.Tensor | None = None) -> torch.Tensor:
            return self.gain * super().forward(x, keep_idx)

    class ScaledProjector(MLPProjector):
        def __init__(self, width: int, gain: float = default, **settings: Any) -> None:
            super().__init__(width, **settings)
            self.gain = gain

        def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
            return self.gain * super().forward(embeddings)

    def scaled_loss(prediction: torch.Tensor, target: torch.Tensor, gain: float = default) -> torch.Tensor:
        return gain * (prediction - target).square().mean()

    def scaled_target(target: torch.Tensor, gain: float = default) -> torch.Tensor:
        return gain * target

    parts: dict[str, Any] = {
        "model.encoder": ScaledEncoder,
        "model.projector": ScaledProjector,
        "loss.prediction": scaled_loss,
        "loss.target_normalization": scaled_target,
    }
    monkeypatch.setitem(cast(dict[str, Any], components.REGISTRIES[chooser]), name, parts[chooser])


SCALED = [
    ("model.encoder", "encoder_gain"),
    ("model.projector", "projector_gain"),
    ("loss.prediction", "scaled_gain"),
    ("loss.target_normalization", "scaled_gain"),
]


@pytest.mark.parametrize(("chooser", "setting"), SCALED)
def test_a_part_of_your_own_is_built_with_its_setting_from_the_config_file_or_the_command_line(
    chooser: str, setting: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    section, kind = chooser.split(".")
    register_scaled(monkeypatch, chooser, "scaled", 1.0)
    register_scaled(monkeypatch, chooser, "threefold", 3.0)

    cli.main(["train", write("default.yaml", **{section: {kind: "scaled"}}), "run.name=default"])
    cli.main(["train", "default.yaml", f"{section}.{setting}=3", "run.name=typed"])
    cli.main(["train", write("mine.yaml", **{section: {kind: "scaled", setting: 3}}), "run.name=written"])
    cli.main(["train", "default.yaml", f"{chooser}=threefold", "run.name=threefold"])

    assert logged("typed") == logged("written") == logged("threefold") != logged("default")
    for name, gain in (("default", 1.0), ("typed", 3.0), ("written", 3.0)):
        assert yaml.safe_load(pathlib.Path("runs", name, "config.yaml").read_text())[section][setting] == gain


@pytest.mark.parametrize(("chooser", "setting"), SCALED)
def test_a_typed_setting_that_the_chosen_part_does_not_take_is_refused(
    chooser: str, setting: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    section, kind = chooser.split(".")
    shipped = next(iter(components.REGISTRIES[chooser]))
    register_scaled(monkeypatch, chooser, "scaled", 1.0)
    unused = f"error: {section}.{setting} is only used when {chooser} is scaled, and it is {shipped!r}."

    path = write("mine.yaml", **{section: {kind: shipped}})
    assert refusal(capsys, "train", path, f"{section}.{setting}=3").endswith(unused)

    path, overrides = tiny("ijepa")
    copied = load_config(path, [*overrides, f"{chooser}=scaled"])
    copied[section][f"{setting}s"] = 3
    pathlib.Path("mine.yaml").write_text(yaml.safe_dump(copied, sort_keys=False))
    unknown = f"Unknown config key {section}.{setting}s. Keys under {section}: "
    assert unknown in refusal(capsys, "train", "mine.yaml")
    assert unknown in refusal(capsys, "train", path, *overrides, f"{chooser}=scaled", f"{section}.{setting}s=3")


@pytest.mark.usefixtures("in_process")
@pytest.mark.parametrize(("chooser", "setting"), SCALED[::2])  # take one part of each section
def test_a_saved_config_with_the_setting_of_a_part_trains_with_another_part_in_a_sweep(
    chooser: str, setting: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    section, kind = chooser.split(".")
    shipped = next(iter(components.REGISTRIES[chooser]))
    register_scaled(monkeypatch, chooser, "scaled", 3.0)

    cli.main(["train", write("plain.yaml", **{section: {kind: shipped}}), "run.name=plain"])
    cli.main(["train", write("own.yaml", **{section: {kind: "scaled"}}), "run.name=own"])
    path = pathlib.Path("runs/own/config.yaml").rename("mine.yaml")
    assert yaml.safe_load(path.read_text())[section][setting] == 3.0
    cli.main(["sweep", write_grid(**{chooser: [shipped, "scaled"]})])

    assert logged("plain") == logged(f"own_{kind}={shipped}_s0")
    assert logged("own") == logged(f"own_{kind}=scaled_s0") != logged("plain")


@pytest.mark.parametrize("chooser", ["loss.prediction", "loss.target_normalization"])
def test_a_regulariser_trains_without_the_loss_that_shares_its_name_and_setting(
    chooser: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def scaled(embeddings: torch.Tensor, step: int, gain: float = 1.0) -> torch.Tensor:
        return gain * hinge_std(embeddings, step)

    register_scaled(monkeypatch, chooser, "scaled", 1.0)
    monkeypatch.setitem(components.REGULARIZERS, "scaled", scaled)

    cli.main(["train", write("default.yaml", loss={"regularizer": "scaled"}), "run.name=default"])
    cli.main(["train", "default.yaml", "loss.scaled_gain=3", "run.name=typed"])

    assert logged("typed") != logged("default")


def test_a_run_saved_without_the_setting_its_part_left_at_the_default_resumes_only_with_that_default(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    register_scaled(monkeypatch, "loss.prediction", "scaled", 1.0)
    path = write("mine.yaml", loss={"prediction": "scaled"})
    cli.main(["train", path])
    config = pathlib.Path("runs/example_fake/config.yaml")
    config.write_text(config.read_text().replace("  scaled_gain: 1.0\n", ""))

    cli.main(["train", path, "run.resume=true"])
    with pytest.raises(SystemExit):
        cli.main(["train", path, "run.resume=true", "loss.scaled_gain=3"])

    assert "loss.scaled_gain differs from it." in capsys.readouterr().err


@pytest.mark.parametrize(("chooser", "setting"), SCALED)
def test_a_part_of_your_own_needs_a_setting_without_a_default(
    chooser: str, setting: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    section, kind = chooser.split(".")
    register_scaled(monkeypatch, chooser, "scaled", inspect.Parameter.empty)

    error = f"error: {chooser} is 'scaled', which needs {section}.{setting}. Set it on the command line or "
    error += "in the config file."
    assert refusal(capsys, "train", write("mine.yaml", **{section: {kind: "scaled"}})).endswith(error)
    assert training.read_config("mine.yaml", [f"{section}.{setting}=3"])[section][setting] == 3.0


class Faded(TransformerPredictor):
    """The transformer predictor with its output scaled down by an argument LeWM has a setting for."""

    __module__ = "jepa_playground.predictor"  # where the guide has you write it

    def __init__(self, dropout: float = 0.0, **settings: Any) -> None:
        super().__init__(**settings)
        self.kept = 1 - dropout

    def forward(self, *inputs: Any, **named: Any) -> torch.Tensor:
        return self.kept * super().forward(*inputs, **named)


@pytest.mark.usefixtures("in_process")
def test_a_predictor_of_your_own_takes_a_setting_that_only_another_method_has(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(components.PREDICTORS, "faded", Faded)
    path, overrides = tiny("ijepa")
    base = load_config(path, overrides)
    base["run"]["name"] = "swept"
    pathlib.Path("mine.yaml").write_text(yaml.safe_dump(base, sort_keys=False))
    base["model"].update(predictor="faded", predictor_dropout=0.5)
    pathlib.Path("written.yaml").write_text(yaml.safe_dump(base, sort_keys=False))

    cli.main(["train", "mine.yaml", "model.predictor=faded", "run.name=default"])
    cli.main(["train", "mine.yaml", "model.predictor_dropout=0.5", "model.predictor=faded", "run.name=typed"])
    cli.main(["train", "written.yaml", "run.name=written"])
    settings: dict[str, list[Any]] = {"model.predictor_dropout": [0.0, 0.5], "model.predictor": ["faded"]}
    cli.main(["sweep", write_grid(**settings)])

    names = ("default", "typed", "written", "swept_predictor_dropout=0.0_s0", "swept_predictor_dropout=0.5_s0")
    default, typed, written, swept_default, swept = map(logged, names)
    assert default == swept_default != typed == written == swept
    configs = [yaml.safe_load(pathlib.Path("runs", name, "config.yaml").read_text()) for name in names]
    assert [config["model"]["predictor_dropout"] for config in configs] == [0.0, 0.5, 0.5, 0.0, 0.5]


def test_a_shipped_predictor_takes_the_same_settings_beside_one_of_your_own(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(components.PREDICTORS, "faded", Faded)
    ijepa, lewm = tiny("ijepa")[0], tiny("lewm")[0]
    fake = ["data.fake_data=true", "runtime.device=cpu"]

    config = training.read_config(lewm, [*fake, "model.predictor_dropout=0.2"])
    assert config["model"]["predictor_dropout"] == 0.2

    with pytest.raises(ValueError, match=r"model\.predictor_dropout"):
        training.read_config(ijepa, [*fake, "model.predictor_dropout=0.2"])
    # LeWM has one token a frame and block_causal reads several.
    config["model"]["predictor_dimension"] = 192
    pathlib.Path("mine.yaml").write_text(yaml.safe_dump(config))
    for path, chosen in (("mine.yaml", []), (lewm, ["model.predictor_dimension=192"])):
        with pytest.raises(ValueError, match=r"model\.predictor_dimension"):
            training.read_config(path, [*fake, *chosen, "model.predictor=block_causal"])
