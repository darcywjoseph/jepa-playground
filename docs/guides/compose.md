# Compose a model from parts

In `jepa-playground` a JEPA is built from general parts, such as an encoder, a predictor and a loss. A YAML config names the choice for each part, meaning a model can be changed through the config file or the command line with a single line. This page lists the parts, gives the loss they make up and shows how to swap them.

## The parts

Each row is a part and the config key that names its choice:

| Part | Config key | Gives |
| --- | --- | --- |
| Views | [`views.type`](../reference/parts.md#viewstype) | masks, V copies of an image, or windows of T frames |
| Encoder | [`model.encoder`](../reference/parts.md#modelencoder) | N tokens of width D |
| Pool | [`model.pool`](../reference/parts.md#modelpool) | one token per image or frame |
| Projector | [`model.projector`](../reference/parts.md#modelprojector) | width P, or the width it is given with `none` |
| Predictor | [`model.predictor`](../reference/parts.md#modelpredictor) | a prediction of width P |
| Prediction loss | [`loss.prediction`](../reference/parts.md#lossprediction) | a scalar |
| Target | [`loss.target`](../reference/parts.md#losstarget) | an EMA copy, a stop-gradient or neither |
| Target normalisation | [`loss.target_normalization`](../reference/parts.md#losstarget_normalization) | the target, in the same shape |
| Regulariser | [`loss.regularizer`](../reference/parts.md#lossregularizer) | a scalar, times `loss.regularizer_weight` |
| Regulariser input | [`loss.regularizer_input`](../reference/parts.md#lossregularizer_input) | the context, or the context and the target |

## The loss

Every shipped method (except V-JEPA 2-AC) trains with this loss:

```text
error = prediction_loss(predictor(context), target_normalization(target))
loss  = error + regularizer_weight * regularizer(embeddings)
```

`context` and `target` are embeddings from the encoder, pool and projector. The other names are parts from the table: `predictor` is `model.predictor`, `prediction_loss` is `loss.prediction`, `target_normalization` is `loss.target_normalization` and `regularizer` is `loss.regularizer`.

## Inspect part choices

List the out-of-the-box choices for a specific part via:

```bash
jepa-playground parts loss.target
```

```text
...
loss.target, in the config of ijepa, lejepa, lewm, vjepa, vjepa2
  ema       Encodes the target with an EMA copy of the encoder, without gradient.
            for ijepa, vjepa, vjepa2
  stopgrad  Encodes the target with the encoder itself, without gradient.
            for all
  backprop  Encodes the target with the encoder itself, with gradient.
            for all
```

The `for` line under each choice lists the methods that accept it.

## The `variant` key

Every config starts with a `variant` key, which names the method whose training code runs. You set it by choosing the shipped config to start from. For example, `ijepa/cifar10_IJEPA` has `variant: ijepa`.

Parts are swapped within a variant. The variant itself fixes what is predicted from what. In the table, B is the batch, and a mask shows K tokens and hides M.

| `variant` | Context | Target | One regulariser batch `[B, P]` |
| --- | --- | --- | --- |
| `ijepa`, `vjepa`, `vjepa2` | shown tokens `[B, K, P]` | hidden tokens `[B, M, P]` | the mean token of each input |
| `lejepa` | V views `[B, V, P]` | their mean `[B, 1, P]` | one view of each image |
| `lewm` | frames and actions, `[B, T-1, P]` and `[B, T-1, C]` | the next frames `[B, T-1, P]` | one time step |
| `vjepa2_ac` | tokens of frames `[B, T-1, N, D]`, actions and states | the next frames' tokens | none |

The first group has no pool. V-JEPA 2-AC freezes its encoder and adds a rollout loss. It has no pool, projector, target or regulariser to choose.

## Swap parts with overrides

This gives I-JEPA the encoder and predictor of V-JEPA 2 and a mean squared error loss, on random images:

```bash
jepa-playground train ijepa/cifar10_IJEPA run.name=ijepa_rope \
    data.fake_data=true optimization.epochs=50 \
    model.encoder=vit_rope model.predictor=transformer_rope \
    loss.prediction=mse
```

A swap can also train and collapse. With `loss.target=backprop` as well, which drops the EMA copy and lets the gradient reach the target, the loss at step 50 is 0.0007 in place of 0.34. The [diagnostics](../metrics.md#collapse) show why:

| Run | `rankme`, step 0 | `rankme`, step 99 | `feature_std`, step 99 |
| --- | --- | --- | --- |
| as above | 64.0 | 14.9 | 0.0925 |
| with `loss.target=backprop` | 59.8 | 1.1 | 0.0026 |

Note: `rankme` of the first run is that of the EMA copy, which lags the encoder being trained. `context_encoder_rankme` gives the trained encoder, 3.4 at step 99.

The checks refuse what cannot run. Other example swaps include:

```bash
# two views of each image, with VICReg's variance and covariance terms
jepa-playground train lejepa/cifar10_LeJEPA run.name=lejepa_vicreg \
    views.num_views=2 loss.regularizer=vicreg

# V-JEPA with the encoder and predictor of V-JEPA 2
jepa-playground train vjepa/kinetics400_VJEPA run.name=vjepa_rope \
    model.encoder=vit_rope model.predictor=transformer_rope
```

## Swap the views in a file

Each view maker has its own settings, so an override of `views.type` is refused. To give I-JEPA the masks of V-JEPA, copy its config and replace the whole `views` section:

```bash
jepa-playground config ijepa/cifar10_IJEPA > ijepa.yaml
```

```yaml
views:
  type: multiblock_3d
  num_target_blocks: [8, 2]
  spatial_scales: [0.15, 0.7]
```

```bash
jepa-playground train ijepa.yaml run.name=ijepa_vjepa_masks \
    data.fake_data=true optimization.max_steps=3
```

## Combinations that are refused

`train` checks the config before it creates the run directory, and stops with an error for these combinations:

| Combination | Reason |
| --- | --- |
| `loss.target=ema` with `lejepa` or `lewm` | These two methods do not keep an EMA copy of the encoder. |
| `loss.regularizer_input=context_and_target` without `loss.target=backprop`, with `ijepa`, `vjepa` or `vjepa2` | The target's embeddings get no gradient. |
| `model.predictor=causal_adaln` with `ijepa` | This predictor takes actions, and I-JEPA gives it mask positions. |
| `model.predictor=transformer` with `lejepa` | This predictor takes token positions, and LeJEPA's whole-image views have none. |
| `views.type: windows` with `ijepa` | I-JEPA needs masks, and `windows` does not make any. |

If the part you need does not exist, see [Add a part](add-a-part.md). Some changes cannot be made by swapping parts, because the training code of the method fixes them. Giving LeJEPA an EMA target is one. For those, see [Add a method](add-a-method.md).
