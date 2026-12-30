# Add a part

If none of the out-of-the-box choices for a part does what you need, you can write your own. How you add it depends on the kind of part:

- A view maker is a class in a Python file of your own. You will need to name it in the config as `module.Class`.
- All other parts (encoders, projectors, predictors, prediction losses, regularisers, target normalisations and planners) can be added to a registry in the `jepa-playground` source code.

Whichever kind you write, it must take the arguments `jepa-playground` passes to it and return what the rest of the model expects. [Signatures](#signatures), at the end of this page, gives these for each kind of part.

## View makers

As an example, we will write a view maker that hides a random share of the tokens, and train I-JEPA with it.

First, save this as `my_views.py` in the directory you run in:

```python
import torch

from jepa_playground.views import Mask, MaskedViews


class RandomViews(MaskedViews):
    """A random share of the tokens as the target, the rest as context."""

    def __init__(self, grid_size: int, target_share: float = 0.5) -> None:
        self.num_tokens = grid_size**2
        self.num_targets = round(self.num_tokens * target_share)

    def sample_masks(self, batch_size: int) -> list[Mask]:
        order = torch.rand(batch_size, self.num_tokens).argsort(dim=1)
        return [Mask(order[:, self.num_targets :], [order[:, : self.num_targets]])]
```

Next, copy a shipped config:

```bash
jepa-playground config ijepa/cifar10_IJEPA > random.yaml
```

Then replace its whole `views` section with:

```yaml
views:
  type: my_views.RandomViews
  target_share: 0.5
```

Finally, train for three steps on random images:

```bash
jepa-playground train random.yaml run.name=random_masks data.fake_data=true optimization.max_steps=3
```

```text
device mps, 2 steps per epoch, 3 steps, 0 warmup steps
epoch 0 step 0 loss 0.4648 lr 1.00e-03 wd 0.040 prediction_loss 0.4648
...
saved runs/random_masks/ckpt.pt
```

Run `eval` from the same directory, because it imports the class again.

For a view maker of your own, the constructor gets `grid_size`, `num_time_steps` and `conditioning_columns` if it has arguments with those names. Its other arguments are the keys of `views`. A masking scheme for clips must take `num_time_steps`.

| Base class | Methods | Method to write | Returns |
| --- | --- | --- | --- |
| `MaskedViews` | I-JEPA, V-JEPA, V-JEPA 2 | `sample_masks(batch_size)` | `num_masks` of `Mask(context_idx, target_idxs)`: token indices `[B, K]` and a list of `[B, M]` |
| `AugmentedViews` | LeJEPA | `__call__(samples)` | `Batch` with inputs `[B * num_views, 3, H, W]`, the views of an image next to each other |
| `WindowViews` | LeWM, V-JEPA 2-AC | `__call__(samples)` | `Batch` with inputs `[B, T, 3, H, W]` and conditioning `[B, T - 1, C]`, where T is `num_frames` |

## Other parts

To add any other part, you edit the `jepa-playground` source code, so you will need to work in a clone of the repository. There are two steps:

1. Write the part in the file that holds the out-of-the-box parts. For example, a prediction loss goes in `jepa_playground/losses.py`.
2. Add it to the registry for its config key, under the name you want to use in the config.

The registries are in `jepa_playground/components.py`, except for the two the table marks:

| Config key | Registry |
| --- | --- |
| `model.encoder` | `ENCODERS` |
| `model.projector` | `PROJECTORS` |
| `model.predictor` | `PREDICTORS` |
| `loss.prediction` | `PREDICTION_LOSSES` |
| `loss.regularizer` | `REGULARIZERS` |
| `loss.target_normalization` | `TARGET_NORMALIZATIONS` in `targets.py` |
| `planner`, for `eval` | `PLANNERS` in `planners/__init__.py` |

For a function `huber` in `losses.py`, the registry becomes:

```python
PREDICTION_LOSSES = {"smooth_l1": losses.smooth_l1, "l1": losses.l1, "mse": losses.mse, "huber": losses.huber}
```

`loss.prediction=huber` then selects it. [`jepa-playground parts`](../reference/parts.md) lists it with the first line of its docstring.

Note: if you are also writing [a method of your own](add-a-method.md), its `train.py` can add parts to these registries, which needs no clone. This does not work for a planner.

## Signatures

A part of your own must have the same signature as the out-of-the-box parts of its kind, as `jepa-playground` calls every part of a kind in the same way. An encoder, projector, predictor or function of the loss may have more arguments, which become settings in the config. This section gives the signature for each kind of part: the arguments it is called with and what it must return.

The comments give tensor shapes, where B is the batch, D the encoder's width and P the width the predictor and the loss see.

An encoder keeps K of its N tokens. `options` holds what the method adds, such as `num_frames` for clips or `class_token`:

```python
class Encoder(nn.Module):
    grid_size: int  # patches along a side
    num_time_steps: int  # tubelets along a clip, 1 for an image
    input_size: tuple  # (H, W) or (T, H, W), which V-JEPA 2-AC reads

    def __init__(self, image_size, patch_size, embedding_dimension, depth, num_heads, **options): ...

    # x [B, 3, H, W] or [B, 3, T, H, W], keep_idx [B, K] -> [B, K, D], or [B, N, D] without keep_idx
    # with class_token=True, one more token in front
    def forward(self, x, keep_idx=None): ...
```

A new argument `width` is the setting `model.encoder_width`. One that the shipped encoder also has, such as `drop_path`, has no such setting.

A projector:

```python
class Projector(nn.Module):
    # the encoder's width, then the model.projector_ settings by name
    def __init__(self, embedding_dimension, hidden, activation, dimension): ...  # activation is a class, such as nn.GELU

    # [..., D] -> [..., P], where P is dimension
    def forward(self, embeddings): ...
```

A new argument `bias` is the setting `model.projector_bias`.

A predictor's constructor gets, by argument name, the `model.predictor_` settings without that prefix and the sizes in `PREDICTOR_SIZES`:

```python
class Predictor(nn.Module):
    requires = "positions"  # or "conditioning", or None

    # I-JEPA, V-JEPA, V-JEPA 2: context [B, K, P], positions.target_idx [B, M] -> [B, M, P]
    # LeWM: context [B, T, P], conditioning [B, T, C] -> [B, T, P]
    # V-JEPA 2-AC: context [B, T, N, P], conditioning [B, T, C] -> [B, T, N, P]
    # LeJEPA: context [B, V, P] -> [B, V, P]
    def forward(self, context, positions=None, conditioning=None): ...
```

A new argument `scale` is the setting `model.predictor_scale`. It cannot have the name of a setting that only other methods have.

The parts of the loss are functions:

```python
def prediction_loss(prediction, target): ...  # two tensors [..., P] of one shape -> scalar
def target_normalization(target): ...  # [..., P] -> the same shape
def regularizer(embeddings, step): ...  # [B, P], the optimiser step -> scalar
```

Any further argument is a setting named after the name you registered the function under. For example, `margin` of a regulariser `hinge_std` is `loss.hinge_std_margin`, and `delta` of a prediction loss `huber` is `loss.huber_delta`.

A `loss.target` is two switches, an EMA copy and a gradient, and the shipped three cover them. Another way to make targets needs [a method of your own](add-a-method.md).

A planner searches H actions of width A. Its keyword-only arguments, except `num_envs`, become settings of `eval <run> plan`:

```python
# cost_fn: [B, S, H, A] -> [B, S] for S candidates
# action_low, action_high: [A], infinite for no limit
# init: [B, H0, A] with H0 <= H, or None
# generators: a list of torch.Generator, one for each of the B episodes
# num_envs: B
# returns [B, H, A]
def plan(cost_fn, horizon, action_low, action_high, init, generators, *, num_envs=1, samples=300): ...
```
