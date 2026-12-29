"""The parts command: every registry is in it, and what it says of each part is read from the code."""

import copy
import importlib
import itertools
import pathlib
import pkgutil

import pytest
import yaml

import jepa_playground
from jepa_playground import cli, collect, components, config, envs, parts, policies, training, variants, views
from jepa_playground.config import shipped_configs
from jepa_playground.data import episodes, images, video
from jepa_playground.parts import REGISTRIES

# what is picked by name and is not a part of a method: the data, the environments and their policies, and the methods.
NOT_PARTS: list[dict] = [
    images.IMAGE_DATASETS,
    images.AUGMENTATIONS,
    video.VIDEO_DATASETS,
    episodes.IMAGE_ENCODERS,
    envs.ENVS,
    policies.POLICIES,
    policies.expert.EXPERTS,
    collect.SETTINGS,
    config.NULL_TYPES,
    components.OWN_ARGUMENTS,
    variants.METHODS,
]


def printed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *args: str
) -> dict[str, list[list[str]]]:
    """Returns the cells of each part `jepa-playground parts <args>` prints under a key, by key.

    They are its name, what it does and, if a method refuses a part of the key, whom it is for.
    """

    monkeypatch.setattr("sys.argv", ["jepa-playground"])
    cli.main(["parts", *args])
    out = capsys.readouterr().out
    assert max(map(len, out.splitlines())) <= parts.WIDTH
    sections = {}
    for heading, *lines in (section.splitlines() for section in out.split("\n\n")[1:]):
        rows: list[list[str]] = []
        for line in lines:
            if line[2] != " ":
                rows.append(line.split(maxsplit=1))
            elif line.strip().startswith("for "):
                rows[-1].append(line.strip())
            else:
                rows[-1][-1] += f" {line.strip()}"
        sections[heading.split(",")[0]] = rows
    return sections


def test_every_registry_of_the_package_is_printed_with_all_its_parts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sections = printed(monkeypatch, capsys)

    known = [*REGISTRIES.values(), *NOT_PARTS]
    for module in pkgutil.walk_packages(jepa_playground.__path__, "jepa_playground."):
        if module.name.endswith("__main__"):
            continue
        for name, value in vars(importlib.import_module(module.name)).items():
            if name.isupper() and isinstance(value, dict) and all(value is not each for each in known):
                code = [part for part in value.values() if callable(part) or "jepa_playground" in type(part).__module__]
                assert not code, f"{module.name}.{name} is neither listed nor in NOT_PARTS"
    assert list(sections) == list(REGISTRIES)
    for key, lines in sections.items():
        assert [name for name, *_ in lines[: len(REGISTRIES[key])]] == list(REGISTRIES[key])


@pytest.mark.parametrize("key", REGISTRIES)
def test_every_part_has_a_line_of_its_own_and_a_method_that_takes_it(key: str) -> None:
    contracts = [parts.contract(key, name) for name in REGISTRIES[key]]

    assert all(contracts) and len(set(contracts)) == len(contracts), contracts
    for name in REGISTRIES[key]:
        assert parts.takers(key, name) != "none", name


def listed(key: str, name: str) -> dict[str, list[tuple[str, ...]]]:
    """Returns the sets of overrides the listing says each method takes the part with, () for none, by method."""

    text = parts.takers(key, name)
    if text == "all":
        return {variant: [()] for variant in parts.methods(key)}
    found = {}
    for group in text.split("; "):
        variants, _, changes = group.partition(" once ")
        settings = [change.split(" is ") for change in changes.split(", and ") if change]
        overrides = [[f"{other}={value}" for value in values.split(" or ")] for other, values in settings]
        found.update(dict.fromkeys(variants.split(", "), list(itertools.product(*overrides))))
    return found


@pytest.mark.parametrize("variant", shipped_configs())
def test_the_listing_agrees_with_what_a_run_of_the_shipped_config_accepts(variant: str, tmp_path: pathlib.Path) -> None:
    shipped = copy.deepcopy(shipped_configs()[variant][1])
    if "encoder_checkpoint" in shipped:
        shipped["encoder_checkpoint"] = None
    else:
        shipped["data"]["fake_data"] = True
    sections = {name: {"type": name} for name in views.VIEWS}
    sections |= {config["views"]["type"]: config["views"] for _, config in shipped_configs().values()}
    sections[shipped["views"]["type"]] = shipped["views"]
    for name, section in sections.items():
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump({**shipped, "views": section}, sort_keys=False))

    def accepted(key: str, name: str, changes: tuple[str, ...] = ()) -> bool:
        views_type = name if key == "views.type" else shipped["views"]["type"]
        try:
            training.read_config(str(tmp_path / f"{views_type}.yaml"), [*changes, f"{key}={name}"])
        except ValueError:
            return False
        return True

    for key, registry in components.REGISTRIES.items():
        if variant not in parts.methods(key):
            continue
        for name in registry:
            says = listed(key, name).get(variant, [])
            assert accepted(key, name) == (says == [()]), (key, name, says)
            assert all(accepted(key, name, changes) for changes in says), (key, name, says)


def test_the_printed_lines_say_who_takes_each_part_of_a_key_that_some_method_refuses_one_of(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sections = printed(monkeypatch, capsys)

    for key, registry in REGISTRIES.items():
        takers = [f"for {parts.takers(key, name)}" for name in registry]
        refused = set(takers) != {"for all"}
        assert [row[2:] for row in sections[key][: len(registry)]] == [[each] if refused else [] for each in takers]


def test_a_newly_registered_part_is_listed_with_its_docstring(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class SmallBlocks(views.MultiBlockViews):
        """Hides small blocks.

        The rest of the docstring is left out.
        """

    monkeypatch.setitem(views.VIEWS, "small_blocks", SmallBlocks)

    *_, last, own, _ = printed(monkeypatch, capsys, "views")["views.type"]

    assert last == ["small_blocks", "Hides small blocks.", "for ijepa"]
    assert own == ["or", "a class of your own, as module.Class from the directory you run in"]


def test_a_newly_registered_part_without_a_docstring_is_listed_by_its_name(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(components.REGULARIZERS, "bare", lambda embeddings, step: embeddings.mean())
    monkeypatch.setitem(components.PREDICTORS, "bare", type("Bare", (components.PREDICTORS["causal_adaln"],), {}))

    assert printed(monkeypatch, capsys, "regularizer")["loss.regularizer"][-1] == ["bare"]
    assert printed(monkeypatch, capsys, "predictor")["model.predictor"][-1] == ["bare", "for lewm"]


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
