"""The parts command: every registry is in it, and what it says of each part is read from the code."""

import dataclasses
import importlib
import pkgutil
import re

import pytest

import jepa_playground
from jepa_playground import cli, components, parts, views
from jepa_playground.parts import REGISTRIES

# what a run or a command line picks by name that is not a part of a method.
NOT_PARTS = {"collect.IMAGE_ENCODERS", "config.NULL_TYPES", "policies.POLICIES", "variants.METHODS"}


def printed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *args: str
) -> dict[str, list[list[str]]]:
    """Returns the cells of each line `jepa-playground parts <args>` prints under a key, by key."""

    monkeypatch.setattr("sys.argv", ["jepa-playground"])
    cli.main(["parts", *args])
    sections = [section.splitlines() for section in capsys.readouterr().out.split("\n\n")]
    return {lines[0].split(",")[0]: [re.split(" {2,}", line.strip()) for line in lines[1:]] for lines in sections}


def test_every_registry_of_the_package_is_printed_with_all_its_parts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sections = printed(monkeypatch, capsys)

    unlisted = set()
    for module in pkgutil.iter_modules(jepa_playground.__path__):
        for name, value in vars(importlib.import_module(f"jepa_playground.{module.name}")).items():
            if name.isupper() and isinstance(value, dict) and all(value is not each for each in REGISTRIES.values()):
                if any(callable(part) or dataclasses.is_dataclass(part) for part in value.values()):
                    unlisted.add(f"{module.name}.{name}")
    assert unlisted == NOT_PARTS
    assert list(sections) == list(REGISTRIES)
    for key, lines in sections.items():
        assert [name for name, *_ in lines[: len(REGISTRIES[key])]] == list(REGISTRIES[key])


@pytest.mark.parametrize("key", REGISTRIES)
def test_every_part_has_a_line_of_its_own_and_a_method_that_takes_it(key: str) -> None:
    contracts = [parts.contract(key, name) for name in REGISTRIES[key]]

    assert all(contracts) and len(set(contracts)) == len(contracts), contracts
    for name in REGISTRIES[key]:
        assert any(parts.takes(variant, key, name) for variant in parts.methods(key)), name


def test_a_part_is_listed_with_the_methods_that_do_not_refuse_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sections = printed(monkeypatch, capsys)

    assert [line[:2] for line in sections["model.predictor"]] == [
        ["none", "for lejepa, lewm"],
        ["transformer", "for ijepa, vjepa"],
        ["transformer_rope", "for ijepa, vjepa, vjepa2"],
        ["causal_adaln", "for lewm"],
        ["block_causal", "for vjepa2_ac"],
    ]
    assert [line[:2] for line in sections["loss.target"]] == [
        ["ema", "for ijepa, vjepa, vjepa2"],
        ["stopgrad", "for all"],
        ["backprop", "for all"],
    ]
    assert [len(line) for line in sections["model.pool"]] == [2, 2]  # no method refuses one


def test_a_newly_registered_part_is_listed_with_its_docstring(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class SmallBlocks(views.MultiBlockViews):
        """Hides small blocks.

        The rest of the docstring is left out.
        """

    monkeypatch.setitem(views.VIEWS, "small_blocks", SmallBlocks)

    *_, last, own = printed(monkeypatch, capsys, "views")["views.type"]

    assert last == ["small_blocks", "for ijepa", "Hides small blocks."]
    assert own == ["or a class of your own, as module.Class from the directory you run in"]


@pytest.mark.parametrize(
    ("name", "keys"),
    [
        ("views", ["views.type"]),
        ("target", ["loss.target"]),
        ("model.encoder", ["model.encoder"]),
        ("planner", ["planner"]),
        ("loss", [key for key in components.REGISTRIES if key.startswith("loss.")]),
    ],
)
def test_a_key_or_a_word_of_it_prints_only_those_registries(
    name: str, keys: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert list(printed(monkeypatch, capsys, name)) == keys
