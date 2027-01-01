"""JEPA variants, each found by its config's `variant` key once its train module has registered it."""

import dataclasses
import functools
import importlib
import pathlib
import pkgutil
from collections.abc import Callable
from typing import Any

import torch

from jepa_playground.config import import_outside
from jepa_playground.data import Labelled
from jepa_playground.data.episodes import EpisodeDataset
from jepa_playground.world_model import WorldModel


@dataclasses.dataclass(frozen=True)
class Method:
    """What the shared tools call in a method's train module.

    Attributes:
        build: build(config, device, phase) returns (model on device, optimiser, training loader, ...), with the number
            of classes fourth if the data has labels. phase is one of the config's phases, or None without any. The
            training loop sets the learning rate and weight decay every step, so the optimiser has neither yet.
        training_step: training_step(model, batch, step) returns a dict of scalars; "loss" is backpropagated.
        load_split: load_split(config, split, phase) returns the unaugmented split with labels; None if the data has
            no labels, so the method cannot be probed.
        load_world_model: load_world_model(config, checkpoint, device) returns the frozen world model a checkpoint
            holds; None for a method that is not a world model.
        held_out_episodes: held_out_episodes(config, num_steps, frameskip) returns windows of episodes training never
            drew; None for a method that is not a world model.
        resolve: resolve(config) sets, in place, the settings the config takes from elsewhere, such as a checkpoint.
            It runs before check and before the config is compared with a run to resume. It raises ValueError, in one
            line, if it cannot read them.
        check: check(config) raises ValueError, in one line, for a setting of the method's that cannot work.
        env: env(config) returns the name of the environment the config's episodes come from, which the evaluation
            then need not be told; None if the config does not say.
        train: train(config) runs the whole training, for the train command; None if the method has no such loop.
        import_weights: import_weights(config, folder) returns the state of the model config builds, with the weights
            its authors publish, read from folder, for the import command; None if the method cannot read them.
        imported_weights_saw_held_out_episodes: whether the weights import_weights reads saw the held-out episodes.
        errors: what train may raise, beyond a missing file or a taken run directory, that is the config's fault.
    """

    build: Callable[[dict[str, Any], torch.device, str | None], tuple[Any, ...]]
    training_step: Callable[[Any, Any, int], dict[str, torch.Tensor]]
    load_split: Callable[[dict[str, Any], str, str | None], Labelled] | None = None
    load_world_model: Callable[[dict[str, Any], dict[str, Any], torch.device], WorldModel] | None = None
    held_out_episodes: Callable[[dict[str, Any], int, int], EpisodeDataset] | None = None
    resolve: Callable[[dict[str, Any]], None] = lambda config: None
    check: Callable[[dict[str, Any]], None] = lambda config: None
    env: Callable[[dict[str, Any]], str | None] = lambda config: None
    train: Callable[[dict[str, Any]], object] | None = None
    import_weights: Callable[[dict[str, Any], pathlib.Path], dict[str, torch.Tensor]] | None = None
    imported_weights_saw_held_out_episodes: bool = False
    errors: tuple[type[Exception], ...] = ()


METHODS: dict[str, Method] = {}


def register(name: str, method: Method) -> None:
    """Makes method the one a config with `variant: <name>` trains, benchmarks and evaluates with."""

    METHODS[name] = method


@functools.cache
def _import_shipped() -> None:
    """Imports each train module of this package, so each shipped method registers itself."""

    for module in pkgutil.walk_packages(__path__, f"{__name__}."):
        if module.name.rpartition(".")[2].startswith("train"):
            importlib.import_module(module.name)


def method(config: dict[str, Any]) -> Method:
    """Returns the registered method of the config's variant: a shipped one's name, or another's train module.

    Raises:
        ValueError: if the config has no variant key, no method is registered under it, or the module it names
            cannot be found.
    """

    _import_shipped()
    variant = config.get("variant")
    known = ", ".join(sorted(METHODS))
    if isinstance(variant, str) and "." in variant and variant not in METHODS:
        hint = (
            f"Set it to one of: {known}, or to the train module of a method of your own, as a dotted name from the "
            "directory you run in."
        )
        import_outside(variant, "variant", variant, hint)
    if "variant" not in config:
        raise ValueError(f"The config has no variant key. Add a top-level `variant:` set to one of: {known}.")
    if variant not in METHODS:
        raise ValueError(f"variant is {variant!r}, which is not known. Set it to one of: {known}.")
    return METHODS[variant]


def final_phase(config: dict[str, Any]) -> str | None:
    """Returns the last of the config's phases, the one whose checkpoint is `ckpt.pt`, or None without phases."""

    return list(config["phases"])[-1] if "phases" in config else None
