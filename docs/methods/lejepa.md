# LeJEPA

Paper: [Balestriero & LeCun, 2025](https://arxiv.org/abs/2511.08544)

LeJEPA trains one encoder, with no EMA copy, no stop-gradient and no predictor. It augments each image several times and
pulls the projection of each view towards the mean projection of that image's views. SIGReg keeps the projections from
collapsing. It is a penalty on how far the projections of a batch are from a standard normal, measured along random
directions.

CIFAR-10 and Imagenette are downloaded to `data/` the first time you train on them. The projector serves the loss alone.
The probes read the output of the linear head before it.

## Train and evaluate

LeJEPA on CIFAR-10; `data.dataset=cifar100` trains on CIFAR-100 instead.

```bash
jepa-playground train lejepa/cifar10_LeJEPA
jepa-playground eval runs/lejepa_cifar10 probe=knn,linear
```

LeJEPA on Imagenette with the settings of the authors' minimal example: a ViT-S/8 on 128-pixel images.

```bash
jepa-playground train lejepa/imagenette_LeJEPA
jepa-playground eval runs/lejepa_imagenette probe=knn,linear
```

For the settings of the probes, read [Evaluate and compare runs](../guides/evaluate.md).

## Parts

A choice after "With" needs that setting changed too. For what each one does, read [Parts](../reference/parts.md).

| Config key | Shipped | Choices |
| --- | --- | --- |
| `views.type` | `augmented` | `augmented` |
| `model.encoder` | `vit` | `vit`, `vit_rope` |
| `model.pool` | `class_token` | `class_token`, `mean` |
| `model.projector` | `mlp` | `none`, `mlp` |
| `model.projector_activation` | `relu` | `relu`, `gelu` |
| `model.predictor` | `none` | `none` |
| `loss.prediction` | `mse` | `smooth_l1`, `l1`, `mse` |
| `loss.target` | `backprop` | `stopgrad`, `backprop` |
| `loss.target_normalization` | `none` | `layer_norm`, `none` |
| `loss.regularizer` | `sigreg` | `none`, `sigreg`, `vicreg` |

`views.type` also takes a class of your own, as `module.Class`. Each choice has settings of its own, so change it in a config file, not on the command line.

## Shipped configs

- [`lejepa/cifar10_LeJEPA`](../reference/configs.md#lejepacifar10_lejepa)
- [`lejepa/imagenette_LeJEPA`](../reference/configs.md#lejepaimagenette_lejepa)
