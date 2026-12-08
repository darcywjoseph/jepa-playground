"""JEPA variants, each found by its config's `variant` key."""

import importlib
from types import ModuleType
from typing import Any

# map variant to train module. Gets imported on first use.
VARIANTS = {
    "ijepa": "jepa_playground.variants.ijepa.train",
    "lejepa": "jepa_playground.variants.lejepa.train",
    "lewm": "jepa_playground.variants.lewm.train",
    "vjepa": "jepa_playground.variants.vjepa.train",
    "vjepa2": "jepa_playground.variants.vjepa2.train",
    "vjepa2_ac": "jepa_playground.variants.vjepa2.train_ac",
}


def train_module(config: dict[str, Any]) -> ModuleType:
    """Returns the train module of the config's variant.

    Raises:
        ValueError: if the config has no variant key or it is not in VARIANTS.
    """

    known = ", ".join(VARIANTS)
    if "variant" not in config:
        raise ValueError(f"The config has no variant key. Add a top-level `variant:` set to one of: {known}.")
    if config["variant"] not in VARIANTS:
        raise ValueError(f"variant is {config['variant']!r}, which is not known. Set it to one of: {known}.")
    return importlib.import_module(VARIANTS[config["variant"]])


def final_phase(config: dict[str, Any]) -> str | None:
    """Returns the last of the config's phases, the one whose checkpoint is `ckpt.pt`, or None without phases."""

    return list(config["phases"])[-1] if "phases" in config else None
