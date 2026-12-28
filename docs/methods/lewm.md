# LeWM

Paper: [Maes et al., 2026](https://arxiv.org/abs/2603.19312)

LeWM is a world model whose encoder and predictor are trained together from pixels and actions. The encoder makes one
latent of each frame, and the predictor guesses the next frame's latent from the latents and actions so far. There is no
EMA copy and no stop-gradient. SIGReg keeps the latents from collapsing. It is a penalty on how far the latents of a
batch are from a standard normal, measured along random directions.

The episodes are not downloaded for you. The [data guide](../guides/data.md) says where to get them and how to record
your own. Set `data.path` to the dataset you have.

`data.split_seed` picks the episodes held out of training. Leave it the same for every `run.seed`, so that all seeds are
evaluated on the same episodes.

Keep the name of the environment in the name of the dataset. `plan`, `state_probe` and `analysis` read it from there,
and otherwise need `env=`.

Training needs the `data` extra. Planning also needs `envs`, and `mujoco` too for Reacher, Cube and Scene.

## Import the published weights

The LeWM authors publish their weights on Hugging Face. `import` turns a `weights.pt` of theirs into a run that `eval`,
`results` and `view` read like one you trained. It downloads nothing, so get the weights with `hf` first. It also reads
the episodes at `data.path`, because `weights.pt` does not hold the mean and spread of their actions. For example, for
PushT:

```bash
hf download quentinll/lewm-pusht weights.pt --local-dir downloads/lewm-pusht
jepa-playground import lewm/pusht_LeWM downloads/lewm-pusht run.name=lewm_pusht_published
jepa-playground eval runs/lewm_pusht_published plan
```

These weights have seen the held-out episodes. The authors hold out a tenth of the windows and not of the episodes, so
they trained on windows of every episode. `eval` still uses the episodes that `data.split_seed` picks, so its scores for
these weights are scores on seen data. Say so wherever you show them beside a run trained here.

`import` checks the weights against the config by their shapes. It cannot notice a change that leaves every
shape the same, such as a changed `model.num_heads`, `model.norm_eps` or `model.projector_activation`, or a changed
`model.predictor_num_heads` and `model.predictor_head_dimension` with the same product, and the scores would then be
wrong. The shipped `lewm/pusht_LeWM` has the same values for these as the authors' code.

The published TwoRoom weights predict from three frames, and the shipped config from one. Import them with a window of
four:

```bash
hf download quentinll/lewm-tworooms weights.pt --local-dir downloads/lewm-tworooms
jepa-playground import lewm/tworoom_LeWM downloads/lewm-tworooms views.num_frames=4 run.name=lewm_tworoom_published
```

The published Cube weights are refused, because their action encoder has another width.

## Train and evaluate

LeWM on the Cube episodes its authors publish, with the settings of their code and paper.

```bash
jepa-playground train lewm/cube_LeWM
jepa-playground eval runs/lewm_cube plan
```

LeWM on the PushT episodes its authors publish, with the settings of their code and paper.

```bash
jepa-playground train lewm/pusht_LeWM
jepa-playground eval runs/lewm_pusht plan
```

LeWM on the Reacher episodes its authors publish, with the settings of their code and paper.

```bash
jepa-playground train lewm/reacher_LeWM
jepa-playground eval runs/lewm_reacher plan
```

LeWM on the Scene episodes published with stable-worldmodel, with the settings of the Cube config.

```bash
jepa-playground train lewm/scene_LeWM
jepa-playground eval runs/lewm_scene plan
```

LeWM on the TwoRoom episodes its authors publish, with the settings of their code and paper.

```bash
jepa-playground train lewm/tworoom_LeWM
jepa-playground eval runs/lewm_tworoom plan
```

`plan` searches with `planner=cem`. The other planners are `icem`, `mppi`, `grad` and `random`. In place of `plan`, `eval` also takes `rollout`, `state_probe` or `analysis`. For the settings of each, read [Evaluate and compare runs](../guides/evaluate.md).

## Parts

A choice after "With" needs that setting changed too. For what each one does, read [Parts](../reference/parts.md).

| Config key | Shipped | Choices |
| --- | --- | --- |
| `views.type` | `windows` | `windows` |
| `model.encoder` | `vit` | `vit`, `vit_rope` |
| `model.pool` | `class_token` | `class_token`, `mean` |
| `model.projector` | `mlp` | `none`, `mlp` |
| `model.projector_activation` | `gelu` | `relu`, `gelu` |
| `model.predictor` | `causal_adaln` | `none`, `causal_adaln` |
| `loss.prediction` | `mse` | `smooth_l1`, `l1`, `mse` |
| `loss.target` | `backprop` | `stopgrad`, `backprop` |
| `loss.target_normalization` | `none` | `layer_norm`, `none` |
| `loss.regularizer` | `sigreg` | `none`, `sigreg`, `vicreg` |
| `loss.regularizer_input` | `context_and_target` | `context`, `context_and_target` |

`views.type` also takes a class of your own, as `module.Class`. Each choice has settings of its own, so change it in a config file, not on the command line.

## Differences from the official code

The official code is [github.com/lucas-maes/le-wm](https://github.com/lucas-maes/le-wm).

- Ten epochs, as the paper says; the official config trains for 100.
- A tenth of the episodes are held out of training and evaluation starts from those. The official code holds out a tenth of the windows, for a validation loss, and evaluates from states of the whole file.
- Actions are normalised inside the model, which stores their mean and spread, not in the data pipeline.
- A window may end on the last row of its episode, with NaN for the actions past it. The official data code leaves those windows out, up to frameskip - 1 per episode.

## Shipped configs

- [`lewm/cube_LeWM`](../reference/configs.md#lewmcube_lewm)
- [`lewm/pusht_LeWM`](../reference/configs.md#lewmpusht_lewm)
- [`lewm/reacher_LeWM`](../reference/configs.md#lewmreacher_lewm)
- [`lewm/scene_LeWM`](../reference/configs.md#lewmscene_lewm)
- [`lewm/tworoom_LeWM`](../reference/configs.md#lewmtworoom_lewm)
