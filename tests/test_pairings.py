"""Every pairing of registered parts trains, or is refused in one line before the run directory is made."""

import itertools
import math
import pathlib
import random
from typing import Any

import pytest
import yaml

from jepa_playground import components, run, training, variants, views
from tests.conftest import read_jsonl
from tests.test_bench import TINY, tiny_config

STEPS = 2
DRAWS = 30  # combinations tried for a pair before it counts as refused
Parts = dict[str, str]  # the name of a part by the key that picks it
Pair = frozenset[tuple[str, str]]


def tiny(variant: str, directory: pathlib.Path) -> dict[str, Any]:
    """The variant's shipped config with a tiny model on fake data, for STEPS steps in each phase it has."""

    config = tiny_config(variant, directory / "no-data")
    for section in config.get("phases", {"": config["optimization"]}).values():
        section["max_steps"] = STEPS
    config["run"].update(dir=str(directory / "runs"), name="run")
    config["logging"]["log_every"] = 1
    return config


def write(config: dict[str, Any], directory: pathlib.Path) -> dict[str, str]:
    """Writes config once for each view maker, with settings of a method that ships it, and returns the files."""

    shipped = [tiny(variant, directory)["views"] for variant in TINY]
    sections = {**{name: {"type": name} for name in views.VIEWS}, **{section["type"]: section for section in shipped}}
    sections[config["views"]["type"]] = config["views"]
    for name, section in sections.items():
        (directory / f"{name}.yaml").write_text(yaml.safe_dump({**config, "views": section}, sort_keys=False))
    return {name: str(directory / f"{name}.yaml") for name in sections}


def train(config: dict[str, Any], name: str) -> list[float]:
    """Trains config in a run called name, checks that every number it logs is finite and returns the losses."""

    config["run"]["name"] = name
    method = variants.method(config)
    assert method.train is not None
    method.train(config)

    path = run.run_dir(config)
    assert (path / "ckpt.pt").is_file()
    records = read_jsonl(path / "metrics.jsonl")
    assert sum("loss" in record for record in records) == STEPS * len(config.get("phases", [""]))
    assert all(math.isfinite(value) for record in records for value in record.values() if isinstance(value, float))
    return [record["loss"] for record in records if "loss" in record]


def pairs(parts: Parts) -> set[Pair]:
    """Returns every two of parts."""

    return {frozenset(two) for two in itertools.combinations(parts.items(), 2)}


def used(parts: Parts, config: dict[str, Any]) -> Parts:
    """Returns those of the parts config holds that change what it trains, which are those an override may set."""

    kept = {}
    for key, name in parts.items():
        try:
            components.check(config, [f"{key}={name}"])
        except components.NeedsSetting:
            continue
        kept[key] = name
    return kept


@pytest.mark.parametrize("variant", TINY)
def test_every_pair_of_parts_trains_or_is_refused_before_the_run_starts(variant: str, tmp_path: pathlib.Path) -> None:
    """Covers every part, and every two parts of different registries, in at least one combination.

    A pair trains if any of DRAWS random combinations that hold it is not refused and uses both parts. A failure that
    takes three parts or more is found only if a combination drawn here holds them.
    """

    config = tiny(variant, tmp_path)
    shipped: Parts = {}
    names = {}
    for key, registry in components.REGISTRIES.items():
        section, setting = key.split(".")
        if setting in config.get(section, {}):
            shipped[key], names[key] = config[section][setting], list(registry)
    files = write(config, tmp_path)
    generator = random.Random(0)
    runs = 0

    def read(parts: Parts) -> dict[str, Any]:
        overrides = [f"{key}={name}" for key, name in parts.items() if name != shipped[key] and key != "views.type"]
        return training.read_config(files[parts["views.type"]], overrides)

    def draw(held: Parts) -> list[Parts]:
        return [{**{key: generator.choice(taken[key]) for key in names}, **held} for _ in range(DRAWS)]

    def accepted(parts: Parts) -> dict[str, Any] | None:
        try:
            return read(parts)
        except ValueError as error:
            message = str(error)
            assert "\n" not in message and any(key in message for key in parts if parts[key] != shipped[key]), message
            assert len(list(tmp_path.glob("runs/*"))) == runs
            return None

    # a part the shipped config refuses may only need another beside it, as an activation needs a projector.
    taken = {key: [name for name in names[key] if accepted({**shipped, key: name})] for key in names}
    for key in names:
        for name in names[key]:
            if name not in taken[key] and any(accepted(parts) for parts in draw({key: name})):
                taken[key].append(name)

    left = {
        frozenset(two): None
        for one, other in itertools.combinations(names, 2)
        for two in itertools.product([(one, name) for name in names[one]], [(other, name) for name in names[other]])
    }
    while left:
        pair = next(iter(left))
        never = {(key, name) for key, name in pair if name not in taken[key]}
        draws = sorted(draw(dict(pair)), key=lambda parts: len(pairs(parts) & left.keys()), reverse=True)
        covered = {two for two in pairs(draws[0]) if two & never} | {pair}
        for parts in draws[: 1 if never else None]:
            drawn = accepted(parts)
            if drawn is None or pair not in pairs(used(parts, drawn)):
                continue
            covered = pairs(used(parts, drawn))
            try:
                train(drawn, str(runs))
            except Exception as error:
                raise AssertionError(f"{variant} was not refused and did not train with {parts}") from error
            runs += 1
            break
        for two in covered:
            left.pop(two, None)
    assert runs


@pytest.mark.parametrize(
    ("variant", "overrides"),
    [
        ("ijepa", ["model.projector=mlp", "loss.regularizer=sigreg", "loss.target=backprop"]),
        ("lejepa", ["loss.target_normalization=layer_norm"]),  # without it the gradient of the target cancels out
    ],
)
def test_each_part_changes_the_losses(variant: str, overrides: list[str], tmp_path: pathlib.Path) -> None:
    config = tiny(variant, tmp_path)
    files = write(config, tmp_path)
    shipped = config["views"]["type"]
    start = training.read_config(files[shipped], overrides)
    losses = {"": train(start, "start")}
    for key, registry in components.REGISTRIES.items():
        section, setting = key.split(".")
        for name in registry if setting in start.get(section, {}) else ():
            part = f"{key}={name}"
            path, added = (files[name], []) if key == "views.type" else (files[shipped], [part])
            try:
                changed = training.read_config(path, [*overrides, *added])
            except ValueError:
                continue
            if name != start[section][setting]:
                losses[part] = train(changed, part)
    same = [(one, other) for one, other in itertools.combinations(losses, 2) if losses[one] == losses[other]]
    assert len(losses) > 5 and not same
