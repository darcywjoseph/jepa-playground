"""Tests for load_config: reading a YAML config and applying `dotted.key=value` overrides."""

import dataclasses
import pathlib
import re
import sys
from typing import Any

import pytest
import torch

import jepa_playground
from jepa_playground import training, variants
from jepa_playground.config import NULL_TYPES, apply_override, experiment_settings, load_config
from jepa_playground.variants.vjepa2 import train as vjepa2_train

VARIANTS = pathlib.Path(jepa_playground.__file__).parent / "variants"

CONFIG_YAML = """
name: baseline
checkpoint: null
data:
  path: data/cifar
  batch_size: 256
  fake_data: false
  crop_scale: [0.3, 1.0]
optimization:
  lr: 1.0e-3
  max_steps: 1000
phases:
  pretrain:
    epochs: 90
    max_steps: null
"""

CONFIG: dict[str, Any] = {
    "name": "baseline",
    "checkpoint": None,
    "data": {"path": "data/cifar", "batch_size": 256, "fake_data": False, "crop_scale": [0.3, 1.0]},
    "optimization": {"lr": 0.001, "max_steps": 1000},
    "phases": {"pretrain": {"epochs": 90, "max_steps": None}},
}


@pytest.fixture
def path(tmp_path: pathlib.Path) -> str:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(CONFIG_YAML)
    return str(config_path)


def changed(section: str, key: str, value: Any) -> dict[str, Any]:
    """Returns CONFIG with one key of one section replaced."""

    return {**CONFIG, section: {**CONFIG[section], key: value}}


def test_no_overrides_returns_the_file_content(path: str) -> None:
    assert load_config(path) == CONFIG


def test_a_shipped_config_is_read_by_its_name_unless_a_file_is_at_that_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    shipped = load_config("ijepa/cifar10_IJEPA")
    (tmp_path / "ijepa").mkdir()
    (tmp_path / "ijepa" / "cifar10_IJEPA").write_text(CONFIG_YAML)

    assert shipped == load_config(str(VARIANTS / "ijepa/configs/cifar10_IJEPA.yaml"))
    assert load_config("ijepa/cifar10_IJEPA") == CONFIG


@pytest.mark.parametrize("name", ["missing.yaml", "ijepa/nope", "ijepa", "."])
def test_a_name_that_is_neither_a_file_nor_a_shipped_config_is_refused(name: str) -> None:
    with pytest.raises(FileNotFoundError, match="neither a file nor the name of a shipped config"):
        load_config(name)


def test_two_loads_return_independent_dicts(path: str) -> None:
    first = load_config(path)
    first["data"]["batch_size"] = 1
    first["data"]["crop_scale"].append(2.0)

    assert load_config(path) == CONFIG


def test_a_nested_key_is_overridden_and_nothing_else_changes(path: str) -> None:
    assert load_config(path, ["data.batch_size=64"]) == changed("data", "batch_size", 64)


def test_a_two_level_nested_key_is_overridden(path: str) -> None:
    assert load_config(path, ["phases.pretrain.epochs=10"]) == {
        **CONFIG,
        "phases": {"pretrain": {"epochs": 10, "max_steps": None}},
    }


def test_a_top_level_key_is_overridden(path: str) -> None:
    assert load_config(path, ["name=long_run"]) == {**CONFIG, "name": "long_run"}


def test_the_later_override_of_a_key_wins(path: str) -> None:
    assert load_config(path, ["data.batch_size=64", "data.batch_size=8"])["data"]["batch_size"] == 8


def test_an_exponent_without_a_dot_is_a_float(path: str) -> None:
    lr = load_config(path, ["optimization.lr=3e-4"])["optimization"]["lr"]

    assert isinstance(lr, float)
    assert lr == 0.0003


def test_an_exponent_without_a_dot_in_the_file_is_a_float_and_a_quoted_one_a_string(tmp_path: pathlib.Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("name: '3e-4'\noptimization:\n  lr: 3e-4\n  decay: 1.0e5\n")

    assert load_config(str(config_path)) == {"name": "3e-4", "optimization": {"lr": 0.0003, "decay": 100000.0}}


def test_an_int_for_a_float_key_is_stored_as_a_float(path: str) -> None:
    lr = load_config(path, ["optimization.lr=1"])["optimization"]["lr"]

    assert isinstance(lr, float)
    assert lr == 1.0


def test_a_whole_number_in_exponent_form_is_an_int_for_an_int_key(path: str) -> None:
    max_steps = load_config(path, ["optimization.max_steps=1e3"])["optimization"]["max_steps"]

    assert isinstance(max_steps, int)
    assert max_steps == 1000


@pytest.mark.parametrize("value", ["1.5", "2.5e0"])
def test_a_fraction_for_an_int_key_is_an_error(path: str, value: str) -> None:
    with pytest.raises(ValueError, match=r"optimization\.max_steps is 1000 \(int\)"):
        load_config(path, [f"optimization.max_steps={value}"])


@pytest.mark.parametrize(
    "override",
    ["data.fake_data=1", "data.fake_data=0.0", "optimization.max_steps=true", "optimization.lr=false"],
)
def test_a_bool_and_a_number_never_stand_in_for_each_other(path: str, override: str) -> None:
    with pytest.raises(ValueError, match=re.escape(override.split("=")[0])):
        load_config(path, [override])


@pytest.mark.parametrize("value", [True, False])
def test_a_bool_key_takes_true_and_false(path: str, value: bool) -> None:
    override = f"data.fake_data={str(value).lower()}"

    assert load_config(path, [override]) == changed("data", "fake_data", value)


@pytest.mark.parametrize(("text", "value"), [("5", 5), ("runs/a.pt", "runs/a.pt"), ("[1, 2]", [1, 2])])
def test_a_null_key_takes_any_type(path: str, text: str, value: Any) -> None:
    assert load_config(path, [f"checkpoint={text}"]) == {**CONFIG, "checkpoint": value}


@pytest.mark.parametrize(("text", "value"), [("100", 100), ("1e2", 100)])
def test_a_null_key_with_a_declared_type_takes_that_type(path: str, text: str, value: int) -> None:
    max_steps = load_config(path, [f"phases.pretrain.max_steps={text}"])["phases"]["pretrain"]["max_steps"]

    assert isinstance(max_steps, int)
    assert max_steps == value


@pytest.mark.parametrize("text", ["abc", "true", "[1]", "1.5"])
def test_a_null_key_with_a_declared_type_refuses_another_type(path: str, text: str) -> None:
    with pytest.raises(
        ValueError, match=r"phases\.pretrain\.max_steps takes int values or null, so it cannot be set to"
    ):
        load_config(path, [f"phases.pretrain.max_steps={text}"])


@pytest.mark.parametrize("config_path", sorted(VARIANTS.glob("*/configs/*.yaml")), ids=lambda p: p.name)
def test_every_null_in_a_shipped_config_has_a_declared_type(config_path: pathlib.Path) -> None:
    def null_keys(section: dict[str, Any]) -> list[str]:
        keys = []
        for key, value in section.items():
            if isinstance(value, dict):
                keys += null_keys(value)
            elif value is None:
                keys.append(key)
        return keys

    assert set(null_keys(load_config(str(config_path)))) <= set(NULL_TYPES)


@pytest.mark.parametrize(
    ("override", "expected"),
    [("horizons=1,4", (1, 4)), ("horizons=1, 4.0", (1, 4)), ("horizons=[2, 3]", (2, 3)), ("horizons=4", (4,))],
)
def test_a_tuple_setting_takes_values_separated_by_commas_a_list_or_one_value(
    override: str, expected: tuple[int, ...]
) -> None:
    settings: dict[str, Any] = {"horizons": (1, 16, 32)}
    apply_override(settings, override)
    assert settings["horizons"] == expected and all(type(value) is int for value in settings["horizons"])


def test_each_value_of_a_tuple_setting_is_checked_against_its_type() -> None:
    with pytest.raises(ValueError, match="horizons"):
        apply_override({"horizons": (1, 16, 32)}, "horizons=1,2.5")


@pytest.mark.parametrize("override", ["data.batch_size=null", "data.batch_size=", "data.path=null"])
def test_null_is_refused_for_a_key_that_holds_a_value(path: str, override: str) -> None:
    key = override.split("=")[0]

    with pytest.raises(ValueError, match=rf"{re.escape(key)} is .* in the config, so it cannot be set to null"):
        load_config(path, [override])


def test_null_switches_off_a_key_with_a_declared_type_that_holds_a_value() -> None:
    settings = {"optimization": {"grad_clip": 1.0}}
    apply_override(settings, "optimization.grad_clip=null")

    assert settings == {"optimization": {"grad_clip": None}}


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("/datasets/cifar-10", "/datasets/cifar-10"),
        ("a=b", "a=b"),
        ("checkpoints/x_{phase}.pt", "checkpoints/x_{phase}.pt"),
        ("'123'", "123"),
    ],
)
def test_a_string_key_takes_strings(path: str, text: str, value: str) -> None:
    assert load_config(path, [f"data.path={text}"]) == changed("data", "path", value)


def test_a_number_for_a_string_key_is_an_error_that_says_to_quote_it(path: str) -> None:
    with pytest.raises(ValueError, match=re.escape("""quote it: data.path="'123'\"""")):
        load_config(path, ["data.path=123"])


def test_a_list_key_takes_a_list(path: str) -> None:
    assert load_config(path, ["data.crop_scale=[0.5, 1.0]"]) == changed("data", "crop_scale", [0.5, 1.0])


def test_a_list_of_ints_for_a_list_of_floats_is_stored_as_floats(path: str) -> None:
    crop_scale = load_config(path, ["data.crop_scale=[1, 1]"])["data"]["crop_scale"]

    assert crop_scale == [1.0, 1.0]
    assert all(isinstance(item, float) for item in crop_scale)


@pytest.mark.parametrize("text", ["[0.5]", "[0.1, 0.5, 1.0]"])
def test_a_list_of_another_length_is_an_error(path: str, text: str) -> None:
    with pytest.raises(ValueError, match=r"data\.crop_scale is \[0\.3, 1\.0\] in the config, so it takes 2 items"):
        load_config(path, [f"data.crop_scale={text}"])


def test_a_list_item_of_another_type_is_an_error_naming_the_item(path: str) -> None:
    with pytest.raises(
        ValueError, match=r"data\.crop_scale\[1\] is 1\.0 \(float\) in the config, so it cannot be set to 'a'"
    ):
        load_config(path, ["data.crop_scale=[0.5, a]"])


def test_a_list_with_one_item_per_mask_takes_any_length_of_its_item_type() -> None:
    config_path = str(VARIANTS / "vjepa/configs/kinetics400_VJEPA.yaml")

    assert load_config(config_path, ["views.num_target_blocks=[8, 2, 4]"])["views"]["num_target_blocks"] == [8, 2, 4]
    with pytest.raises(ValueError, match=r"views\.num_target_blocks\[2\] is 2 \(int\) in the config"):
        load_config(config_path, ["views.num_target_blocks=[8, 2, 0.5]"])


def test_a_scalar_for_a_list_key_is_an_error(path: str) -> None:
    with pytest.raises(ValueError, match=r"data\.crop_scale is \[0\.3, 1\.0\] \(list\)"):
        load_config(path, ["data.crop_scale=0.5"])


def test_an_unknown_top_level_key_is_an_error_listing_the_top_level_keys(path: str) -> None:
    with pytest.raises(ValueError, match="nmae. Keys at the top level: checkpoint, data, name, optimization, phases"):
        load_config(path, ["nmae=x"])


def test_an_unknown_nested_key_is_an_error_listing_the_keys_of_its_section(path: str) -> None:
    with pytest.raises(ValueError, match=r"optimization\.learning_rate\. Keys under optimization: lr, max_steps"):
        load_config(path, ["optimization.learning_rate=3e-4"])


def test_a_key_below_a_value_is_an_error(path: str) -> None:
    with pytest.raises(ValueError, match=r"optimization\.lr\.x: optimization\.lr is a value"):
        load_config(path, ["optimization.lr.x=1"])


def test_overriding_a_whole_section_is_an_error_naming_its_keys(path: str) -> None:
    with pytest.raises(ValueError, match=r"optimization is a section.*optimization\.lr, optimization\.max_steps"):
        load_config(path, ["optimization=1"])


@pytest.mark.parametrize("override", ["optimization.lr", "=1", "a..b=1", "optimization.=1"])
def test_a_malformed_override_is_an_error_showing_the_expected_form(path: str, override: str) -> None:
    with pytest.raises(ValueError, match=re.escape(f"Override {override!r} is not of the form section.key=value")):
        load_config(path, [override])


def test_a_value_that_is_not_yaml_is_an_error(path: str) -> None:
    with pytest.raises(ValueError, match=r"data\.crop_scale .* is not valid YAML"):
        load_config(path, ["data.crop_scale=[0.5,"])


@pytest.mark.parametrize("content", ["", "- 1\n- 2\n"])
def test_a_file_whose_top_level_is_not_a_mapping_is_an_error_naming_it(tmp_path: pathlib.Path, content: str) -> None:
    config_path = tmp_path / "bad.yaml"
    config_path.write_text(content)

    with pytest.raises(ValueError, match=re.escape(f"{config_path} must hold a mapping")):
        load_config(str(config_path))


def test_a_missing_file_is_a_file_not_found_error(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(str(tmp_path / "missing.yaml"))


def edited_ijepa_config(tmp_path: pathlib.Path, old: str, new: str) -> str:
    """Writes the shipped I-JEPA config with old replaced by new and returns its path."""

    text = (VARIANTS / "ijepa/configs/cifar10_IJEPA.yaml").read_text()
    assert old in text
    config_path = tmp_path / "mine.yaml"
    config_path.write_text(text.replace(old, new))
    return str(config_path)


def test_a_key_the_shipped_config_lacks_is_an_error_naming_the_file_and_the_key(tmp_path: pathlib.Path) -> None:
    config_path = edited_ijepa_config(tmp_path, "  lr: 1.0e-3\n", "  lr: 1.0e-3\n  learning_rate: 1.0e-3\n")

    with pytest.raises(
        ValueError,
        match=rf"{re.escape(config_path)} does not fit .*cifar10_IJEPA\.yaml.*"
        r"Unknown config key optimization\.learning_rate\. Keys under optimization:",
    ):
        load_config(config_path)


def test_a_key_the_file_leaves_out_is_an_error_naming_the_file_and_the_key(tmp_path: pathlib.Path) -> None:
    config_path = edited_ijepa_config(tmp_path, "  knn_every: null", "  # knn_every: null")

    with pytest.raises(
        ValueError,
        match=rf"{re.escape(config_path)} does not fit .*cifar10_IJEPA\.yaml.*Missing config key eval\.knn_every\.",
    ):
        load_config(config_path)


def test_every_key_left_out_of_a_section_is_named(tmp_path: pathlib.Path) -> None:
    config_path = edited_ijepa_config(tmp_path, "  knn_every: null", "  # knn_every: null")
    text = pathlib.Path(config_path).read_text()
    pathlib.Path(config_path).write_text(text.replace("  probe_lr:", "  # probe_lr:"))

    with pytest.raises(ValueError, match=r"Missing config keys eval\.probe_lr, eval\.knn_every\."):
        load_config(config_path)


def test_a_value_of_another_type_than_the_shipped_config_is_an_error(tmp_path: pathlib.Path) -> None:
    config_path = edited_ijepa_config(tmp_path, "  lr: 1.0e-3\n", "  lr: '1.0e-3'\n")

    with pytest.raises(ValueError, match=r"optimization\.lr is 0\.001 \(float\) in the config"):
        load_config(config_path)


def test_a_file_value_takes_the_type_of_the_shipped_config(tmp_path: pathlib.Path) -> None:
    config_path = edited_ijepa_config(tmp_path, "  lr: 1.0e-3\n", "  lr: 1\n")

    lr = load_config(config_path)["optimization"]["lr"]

    assert isinstance(lr, float)
    assert lr == 1.0


def test_a_file_may_list_any_augmentation(tmp_path: pathlib.Path) -> None:
    config_path = edited_ijepa_config(
        tmp_path, "    random_resized_crop:", "    random_horizontal_flip: {p: 0.5}\n    random_resized_crop:"
    )

    assert load_config(config_path)["data"]["augmentations"]["random_horizontal_flip"] == {"p": 0.5}


def test_the_config_of_a_run_is_read_as_it_is_without_the_shipped_check(tmp_path: pathlib.Path) -> None:
    config_path = edited_ijepa_config(tmp_path, "  lr: 1.0e-3\n", "  lr: 1.0e-3\n  dropped: 1\n")

    assert load_config(config_path, check_shipped=False)["optimization"]["dropped"] == 1


def test_a_bad_override_on_the_command_line_exits_with_usage_and_one_line_naming_the_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = str(VARIANTS / "ijepa/configs/cifar10_IJEPA.yaml")
    monkeypatch.setattr(sys, "argv", ["train.py", config_path, "optimization.learning_rate=3e-4"])
    # If the override were wrongly accepted, fail here rather than start a real CIFAR-10 training.
    refuse = dataclasses.replace(
        variants.METHODS["ijepa"], train=lambda config: pytest.fail("main() trained despite a bad override")
    )
    monkeypatch.setitem(variants.METHODS, "ijepa", refuse)

    with pytest.raises(SystemExit) as exit_info:
        training.main()

    assert exit_info.value.code == 2
    usage, error = capsys.readouterr().err.splitlines()
    assert usage.startswith("usage: train.py")
    assert error.startswith("train.py: error: Unknown config key optimization.learning_rate. Keys under optimization:")


def test_vjepa2_with_a_pretrain_checkpoint_skips_pretrain_and_starts_the_cooldown_from_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pretrained = {"weight": torch.arange(3.0)}
    torch.save({"model": pretrained}, tmp_path / "pretrain.pt")
    config_path = str(VARIANTS / "vjepa2/configs/kinetics400_VJEPA2.yaml")
    overrides = [f"pretrain_checkpoint={tmp_path}/pretrain.pt", f"run.dir={tmp_path}/runs", "runtime.device=cpu"]
    monkeypatch.setattr(sys, "argv", ["train.py", config_path, *overrides])
    calls: list[tuple[str, dict[str, torch.Tensor] | None, pathlib.Path]] = []
    monkeypatch.setattr(
        vjepa2_train,
        "train_phase",
        lambda config, phase, init, path, settings, probe: calls.append((phase, init, path)),
    )

    training.main()

    [(phase, init, path)] = calls
    assert phase == "cooldown"
    assert init is not None and torch.equal(init["weight"], pretrained["weight"])
    assert path == tmp_path / "runs" / "vjepa2_kinetics400"


def test_runs_on_another_device_or_worker_count_are_not_seeds_of_one_experiment() -> None:
    data = {"dataset": "cifar10", "num_workers": 0, "data_dir": "a"}
    config = {"runtime": {"device": "cpu"}, "data": data, "run": {"seed": 0}}
    moved = {"runtime": {"device": "cpu"}, "data": {**data, "data_dir": "b"}, "run": {"seed": 1}}
    other = {"runtime": {"device": "mps"}, "data": {**data, "num_workers": 2}, "run": {"seed": 0}}

    assert experiment_settings(config) == experiment_settings(moved)
    assert experiment_settings(config) != experiment_settings(other)
