"""Ways to make the prediction target: which encoder encodes it and whether the loss reaches that encoder."""

import dataclasses


@dataclasses.dataclass(frozen=True)
class Target:
    """One way to make the target.

    Attributes:
        copies: the target encoder is its own copy of the encoder, moved toward it by EMA.
        gradient: the loss backpropagates through the target branch.
    """

    copies: bool
    gradient: bool


EMA = Target(copies=True, gradient=False)
STOPGRAD = Target(copies=False, gradient=False)
BACKPROP = Target(copies=False, gradient=True)
TARGETS = {"ema": EMA, "stopgrad": STOPGRAD, "backprop": BACKPROP}
