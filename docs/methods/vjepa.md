# V-JEPA

Paper: [Bardes et al., 2024](https://arxiv.org/abs/2404.08471)

V-JEPA hides blocks of patches through every frame of a clip and predicts their embeddings from the patches that are
left. The targets come from a second encoder, which sees the whole clip. It is an exponential moving average (EMA) of
the encoder being trained and gets no gradient. V-JEPA relies on that copy to avoid collapse. The shipped loss has no
penalty on the embeddings.

Kinetics-400 is not downloaded for you. The [data guide](../guides/data.md) says which files to fetch and where to put
them. The first run decodes every video and keeps the frames in a cache file in `data.data_dir`. A new
`model.image_size` or `data.frameskip` means decoding them again.

The probes read the EMA copy, on the clip at the centre of each video.

## Train and evaluate

Train V-JEPA on a subset of Kinetics-400.

```bash
jepa-playground train vjepa/kinetics400_VJEPA
jepa-playground eval runs/vjepa_kinetics400 probe=knn,linear
```

For the settings of the probes, read [Evaluate and compare runs](../guides/evaluate.md).

## Parts

A choice after "With" needs that setting changed too. For what each one does, read [Parts](../reference/parts.md).

| Config key | Shipped | Choices |
| --- | --- | --- |
| `views.type` | `multiblock_3d` | `multiblock_3d` |
| `model.encoder` | `vit` | `vit`, `vit_rope` |
| `model.projector` | `none` | `none`, `mlp` |
| `model.projector_activation` | `gelu` | With `model.projector=mlp`: `relu`, `gelu` |
| `model.predictor` | `transformer` | `transformer`, `transformer_rope` |
| `loss.prediction` | `l1` | `smooth_l1`, `l1`, `mse` |
| `loss.target` | `ema` | `ema`, `stopgrad`, `backprop` |
| `loss.target_normalization` | `layer_norm` | `layer_norm`, `none` |
| `loss.regularizer` | `none` | `none`, `sigreg`, `vicreg` |
| `loss.regularizer_input` | `context` | With `loss.regularizer=sigreg` or `vicreg`: `context`. With `loss.regularizer=sigreg` or `vicreg` and `loss.target=backprop`: `context_and_target` |

`views.type` also takes a class of your own, as `module.Class`. Each choice has settings of its own, so change it in a config file, not on the command line.

## Shipped configs

- [`vjepa/kinetics400_VJEPA`](../reference/configs.md#vjepakinetics400_vjepa)
