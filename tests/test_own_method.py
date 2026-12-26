"""The config of a method of your own is refused for a slip in a setting of your own part, as a shipped one's is."""

import inspect
import pathlib
import sys
from typing import Any

import pytest
import torch
import yaml

from jepa_playground import cli, components, new, variants
from jepa_playground.config import load_config
from jepa_playground.example import train as example
from jepa_playground.predictor import TransformerPredictor
from tests.conftest import IJEPA_CONFIG, TINY_IMAGE_MODEL, VARIANTS
from tests.test_bench import tiny_config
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


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("loss", "hinge_sdt_margin"),
        ("loss", "hinge_std_threshold"),
        ("loss", "sigreg_num_slice"),
        ("model", "predictor_gat"),
        ("model", "predictr_gate"),
    ],
)
def test_a_misspelt_setting_of_a_part_is_refused(section: str, key: str, capsys: pytest.CaptureFixture[str]) -> None:
    path = write("mine.yaml", **{section: {key: 3}})
    part, settings = {
        "loss": ("regularizer", "hinge_std_margin, regularizer_input, regularizer_weight, sigreg_num_slices"),
        "model": (
            "predictor",
            "predictor_depth, predictor_dimension, predictor_dropout, predictor_gate, predictor_head_dimension, "
            "predictor_mlp_dimension, predictor_num_heads, predictor_output_hidden",
        ),
    }[section]

    error = (
        f"error: Unknown config key {section}.{key}. No {part} takes it and no code in {new.EXAMPLE} names it. "
        f"The settings of a {part} under {section}: {settings}."
    )
    assert refusal(capsys, "train", path).endswith(error)
    assert refusal(capsys, "sweep", write_grid(**{"optimization.lr": [1e-3]})).endswith(error)


def test_a_key_the_code_of_the_method_reads_is_kept_however_like_a_setting_it_looks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = new.copy_example("scheduled_jepa")
    (folder / "schedule.py").write_text('def every(config):\n    return config["loss"]["sigreg_every"]\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    config = yaml.safe_load(pathlib.Path(write("mine.yaml", loss={"regularizer": "sigreg"})).read_text())
    config["variant"] = "scheduled_jepa.train"
    config["loss"]["sigreg_every"] = 4
    pathlib.Path("mine.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    # part of a longer name in the code is not the key itself.
    config["loss"]["sigreg_ever"] = 4
    pathlib.Path("misspelt.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    try:
        assert "Unknown config key loss.sigreg_ever. " in refusal(capsys, "train", "misspelt.yaml")
        cli.main(["train", "mine.yaml"])
    finally:
        variants.METHODS.pop("scheduled_jepa.train", None)
        for name in [name for name in sys.modules if name.partition(".")[0] == "scheduled_jepa"]:
            del sys.modules[name]

    assert saved("example_fake")["sigreg_every"] == 4


@pytest.mark.parametrize("key", ["variance_weight", "temperature", "covariance_margin"])
def test_a_key_unlike_any_setting_of_a_part_is_left_to_the_method(key: str) -> None:
    cli.main(["train", write("mine.yaml", loss={key: 0.5}, model={key: 0.5})])

    assert saved("example_fake")[key] == 0.5


@pytest.mark.usefixtures("in_process")
def test_a_setting_of_a_part_takes_the_type_of_its_default(capsys: pytest.CaptureFixture[str]) -> None:
    for section, key, argument in (("loss", "hinge_std_margin", "1.0"), ("model", "predictor_gate", "1.0")):
        path = write("mine.yaml", **{section: {key: "abc"}})
        assert refusal(capsys, "train", path).endswith(
            f"error: mine.yaml: {section}.{key} is {argument} (float) by default, so it cannot be set to 'abc' (str)."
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
@pytest.mark.parametrize("value", [1, True, 1.5])
def test_a_number_in_place_of_a_section_of_a_shipped_method_is_refused_in_one_line(
    section: str, value: float, capsys: pytest.CaptureFixture[str]
) -> None:
    config = yaml.safe_load((VARIANTS / IJEPA_CONFIG).read_text())
    config["data"]["fake_data"] = True
    config["optimization"]["max_steps"] = 1
    pathlib.Path("mine.yaml").write_text(yaml.safe_dump({**config, section: value}))

    error = refusal(capsys, "train", "mine.yaml")

    assert f"error: mine.yaml does not fit jepa_playground/variants/{IJEPA_CONFIG}" in error
    assert f"{section} is {{" in error
    assert error.endswith(f"so it cannot be set to {value} ({type(value).__name__}).")


def test_a_whole_number_default_takes_a_fraction_only_if_the_argument_is_a_float(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def annotated(embeddings: torch.Tensor, step: int, margin: float = 1) -> torch.Tensor:
        return hinge_std(embeddings, step, margin)

    def bare(embeddings: torch.Tensor, step: int, margin=1) -> torch.Tensor:  # type: ignore[no-untyped-def]
        return hinge_std(embeddings, step, margin)

    monkeypatch.setitem(components.REGULARIZERS, "annotated", annotated)
    monkeypatch.setitem(components.REGULARIZERS, "bare", bare)
    path, overrides = tiny("ijepa")
    write("mine.yaml", loss={"regularizer": "bare", "bare_margin": 0.5})

    error = "loss.bare_margin is 1 (int) by default, so it cannot be set to 0.5 (float)."
    command = ["train", path, *overrides]
    assert refusal(capsys, *command, "loss.regularizer=bare", "loss.bare_margin=0.5").endswith(error)
    assert refusal(capsys, "train", "mine.yaml").endswith(error)
    copied = load_config(path, [*overrides, "loss.regularizer=bare"])
    copied["loss"]["bare_margin"] = 0.5
    pathlib.Path("copied.yaml").write_text(yaml.safe_dump(copied, sort_keys=False))
    assert refusal(capsys, "train", "copied.yaml").endswith(error)

    cli.main([*command, "loss.regularizer=annotated", "loss.annotated_margin=0.5", "run.name=half"])
    cli.main([*command, "loss.regularizer=annotated", "run.name=default"])
    assert [saved(name)["annotated_margin"] for name in ("half", "default")] == [0.5, 1.0]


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

    error = "loss.scaled_scale takes float values, so it cannot be set to "
    assert error + "'abc' (str)." in refusal(capsys, *command, "loss.scaled_scale=abc")
    assert error + "None (NoneType)." in refusal(capsys, *command, "loss.scaled_scale=null")
    written = write("mine.yaml", loss={"regularizer": "scaled", "scaled_scale": "abc"})
    assert error + "'abc' (str)." in refusal(capsys, "train", written)

    cli.main(["train", write("mine.yaml", loss={"regularizer": "scaled", "scaled_scale": 2}), "loss.scaled_scale=0.5"])
    assert saved("example_fake")["scaled_scale"] == 0.5


def test_a_missing_argument_of_a_predictor_of_your_own_says_where_to_set_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Needy(Gated):
        def __init__(self, gate: float, **settings: Any) -> None:
            super().__init__(gate, **settings)

    monkeypatch.setitem(components.PREDICTORS, "needy", Needy)
    path, overrides = tiny("ijepa")
    command = ["train", path, *overrides, "model.predictor=needy"]

    assert refusal(capsys, *command).endswith(
        "error: model.predictor is 'needy', which needs model.predictor_gate. Set it on the command line or in the "
        "config file."
    )
    cli.main([*command, "model.predictor_gate=0.5", "run.name=set"])
    assert logged("set")


def test_vjepa2_ac_which_has_no_regulariser_takes_no_setting_of_one(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tiny_config("vjepa2_ac", tmp_path)
    config["optimization"]["max_steps"] = 1
    pathlib.Path("mine.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    known = f"Keys under loss: {', '.join(sorted(config['loss']))}."

    for setting in ("loss.sigreg_num_slices=5", "loss.hinge_std_margin=5"):
        key = setting.partition("=")[0]
        assert refusal(capsys, "train", "mine.yaml", setting).endswith(f"error: Unknown config key {key}. {known}")


def test_training_called_from_python_saves_the_defaults_of_the_parts() -> None:
    config = load_config(write("mine.yaml"))
    assert "hinge_std_margin" not in config["loss"]

    example.train(config)

    assert saved("example_fake")["hinge_std_margin"] == 1.0
    assert yaml.safe_load(pathlib.Path("runs/example_fake/config.yaml").read_text())["model"]["predictor_gate"] == 1.0
