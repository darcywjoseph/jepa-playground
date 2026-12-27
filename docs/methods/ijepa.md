# I-JEPA

Paper: [Assran et al., 2023](https://arxiv.org/abs/2301.08243)

I-JEPA hides four blocks of an image's patches and predicts their embeddings from the patches around them. The targets
come from a second encoder, which sees the whole image. It is an exponential moving average (EMA) of the encoder being
trained and gets no gradient. I-JEPA relies on that copy to avoid collapse. The shipped loss has no penalty on the
embeddings.

CIFAR-10 is downloaded to `data/` the first time you train. The probes read the EMA copy, averaged over the patches, not
the encoder that the gradients train.

## Train and evaluate

I-JEPA on CIFAR-10; `data.dataset=cifar100` trains on CIFAR-100 instead.

```bash
jepa-playground train ijepa/cifar10_IJEPA
jepa-playground eval runs/ijepa_cifar10 probe=knn,linear
```

For the settings of the probes, read [Evaluate and compare runs](../guides/evaluate.md).

## Parts

A choice after "With" needs that setting changed too. For what each one does, read [Parts](../reference/parts.md).

| Config key | Shipped | Choices |
| --- | --- | --- |
| `views.type` | `multiblock` | `multiblock`, `multiblock_3d` |
| `model.encoder` | `vit` | `vit`, `vit_rope` |
| `model.projector` | `none` | `none`, `mlp` |
| `model.projector_activation` | `gelu` | With `model.projector=mlp`: `relu`, `gelu` |
| `model.predictor` | `transformer` | `transformer`, `transformer_rope` |
| `loss.prediction` | `smooth_l1` | `smooth_l1`, `l1`, `mse` |
| `loss.target` | `ema` | `ema`, `stopgrad`, `backprop` |
| `loss.target_normalization` | `layer_norm` | `layer_norm`, `none` |
| `loss.regularizer` | `none` | `none`, `sigreg`, `vicreg` |
| `loss.regularizer_input` | `context` | With `loss.regularizer=sigreg` or `vicreg`: `context`. With `loss.regularizer=sigreg` or `vicreg` and `loss.target=backprop`: `context_and_target` |

`views.type` also takes a class of your own, as `module.Class`. Each choice has settings of its own, so change it in a config file, not on the command line.

## Shipped configs

- [`ijepa/cifar10_IJEPA`](../reference/configs.md#ijepacifar10_ijepa)
