# V-JEPA 2

Paper: [Assran et al., 2025](https://arxiv.org/abs/2506.09985)

V-JEPA 2 has the masks, the loss and the EMA target encoder of [V-JEPA](vjepa.md), and relies on the same copy to avoid
collapse. Its encoder and predictor use rotary position embeddings (RoPE), and it trains in two phases. `pretrain` warms
the learning rate up and then holds it. `cooldown` starts from the weights of `pretrain`, trains on longer clips and
lowers the learning rate to its final value.

One `train` command runs both phases. `pretrain` saves `ckpt-pretrain.pt` and `cooldown` saves `ckpt.pt`, which is the
checkpoint that `eval` and [V-JEPA 2-AC](vjepa2-ac.md) read. Epochs, batch size and `max_steps` are set for each phase,
as in `phases.pretrain.max_steps=100`. To try another cooldown without repeating `pretrain`, start a new run with
`pretrain_checkpoint` set to the first run's `ckpt-pretrain.pt`.

Only the RoPE parts carry their weights to a longer clip. With `model.encoder=vit` or `model.predictor=transformer`,
give both phases the same `num_frames`.

Kinetics-400 is not downloaded for you. The [data guide](../guides/data.md) says which files to fetch and where to put
them.

## Train and evaluate

Train V-JEPA 2 on a subset of Kinetics-400.

```bash
jepa-playground train vjepa2/kinetics400_VJEPA2
jepa-playground eval runs/vjepa2_kinetics400 probe=knn,linear
```

For the settings of the probes, read [Evaluate and compare runs](../guides/evaluate.md).

## Parts

A choice after "With" needs that setting changed too. For what each one does, read [Parts](../reference/parts.md).

| Config key | Shipped | Choices |
| --- | --- | --- |
| `views.type` | `multiblock_3d` | `multiblock_3d` |
| `model.encoder` | `vit_rope` | `vit_rope`. With `phases.cooldown.num_frames=16`: `vit` |
| `model.projector` | `none` | `none`, `mlp` |
| `model.projector_activation` | `gelu` | With `model.projector=mlp`: `relu`, `gelu` |
| `model.predictor` | `transformer_rope` | `transformer_rope`. With `phases.cooldown.num_frames=16`: `transformer` |
| `loss.prediction` | `l1` | `smooth_l1`, `l1`, `mse` |
| `loss.target` | `ema` | `ema`, `stopgrad`, `backprop` |
| `loss.target_normalization` | `layer_norm` | `layer_norm`, `none` |
| `loss.regularizer` | `none` | `none`, `sigreg`, `vicreg` |
| `loss.regularizer_input` | `context` | With `loss.regularizer=sigreg` or `vicreg`: `context`. With `loss.regularizer=sigreg` or `vicreg` and `loss.target=backprop`: `context_and_target` |

`views.type` also takes a class of your own, as `module.Class`. Each choice has settings of its own, so change it in a config file, not on the command line.

## Differences from the official code

- The cooldown starts with a new optimiser state; the official one carries it over from pretraining.
- Clips take every `data.frameskip`-th frame; the official code samples 4 frames per second.
- The cooldown's learning rate falls to its final value; the official schedule is stretched by 1.25 and ends above it.

## Shipped configs

- [`vjepa2/kinetics400_VJEPA2`](../reference/configs.md#vjepa2kinetics400_vjepa2)
