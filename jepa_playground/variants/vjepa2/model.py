"""V-JEPA 2 [V-JEPA with 3D-RoPE]

V-JEPA objective is unchanged (L1 loss, short- and long-range tube masks,
EMA target encoder) in v2.
Changes are to scale (ViT-g, 22M videos), 3D-RoPE and the training
recipe (warmup-constant learning rate, then a cooldown on longer clips).
"""

from typing import Any

from jepa_playground.variants.vjepa.model import VJEPA


class VJEPA2(VJEPA):
    """V-JEPA 2 = V-JEPA instance with 3D-RoPE on."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(use_rope=True, **kwargs)
