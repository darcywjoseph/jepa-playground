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

## Scores on PushT

The published PushT weights are compared here with a model trained with `lewm/pusht_LeWM`, for 10 epochs and with one
seed. Both planned from the same 200 starts, all in episodes that our model did not train on. The published weights did,
as explained above.

There are two copies of the dataset. The file that the [data guide](../guides/data.md) downloads holds JPEG frames. The
authors' HDF5 file after `convert` holds PNG frames, and our model was trained on that one. The planner's noise also
moves the scores, and each device draws it differently from the same seed. The table below has one comparison per row,
with 95% intervals in brackets. "Solved alone" counts the episodes that only our model solved, then those that only the
published weights solved, and p is from the exact McNemar test on them.

| Frames | Device | Our model | Published | Difference in points | Solved alone | p |
| --- | --- | --- | --- | --- | --- | --- |
| PNG | `mps` | 91.5% (86.8 to 94.6) | 87% (81.6 to 91.0) | 4.5 (-0.9 to 10.1) | 19 and 10 | 0.14 |
| JPEG | `mps` | 93% (88.6 to 95.8) | 90.5% (85.6 to 93.8) | 2.5 (-2.2 to 7.4) | 13 and 8 | 0.38 |
| PNG | `cpu` | 95% (91.0 to 97.3) | 88% (82.8 to 91.8) | 7 (2.2 to 12.2) | 19 and 5 | 0.007 |

Our model did better in all three, but only the last difference is clear of zero. Our model is also a single training
seed, which says little about the two recipes.

The `mps` rows are from `eval <run> plan episodes=200 --device mps` at commit `c630dab`, with otherwise the default
settings: a goal 25 steps ahead, a budget of 50 steps, `seed=42`, and `cem` with 300 samples and 30 iterations. The
`cpu` row has the same settings, but a script that calls the same planning code produced it. On 50 episodes of our
model, the script and `eval --device cpu` solved and failed the same ones. All three were run on an Apple M5. Our model
was trained on an RTX 3090 with the training code of commit `c9b0aa6`.

The authors' evaluation config for PushT has the same goal, budget and search. For other environments the paper gives
other settings, such as 10 iterations.

The paper reports 96.0 ± 2.83 on PushT, over three training seeds. The authors' code plans 50 episodes, with starts from
the whole file. From the starts it draws with its seed of 42, the published weights scored 90% to 98% here, over six
draws of the planner's noise on the CPU of the same Apple M5. These too came from a script around the same planning
code.

## Scores on TwoRoom

The published TwoRoom weights planned from 200 held-out starts in the episodes that the LeWM authors publish, with the
default planner and then with random plans. The table below has 95% intervals in brackets. 21 of the 200 starts are at
the goal already, and the last column leaves them out.

| Planner | Solved | Solved, of the starts not at the goal |
| --- | --- | --- |
| `cem` | 84% (78.3 to 88.4) | 82% (75.9 to 87.0) |
| `random` | 32% (25.9 to 38.8) | 24% (18.4 to 30.8) |

The difference is 52 points (44.4 to 58.5). The published weights trained on these episodes, so 84% is a score on seen
data. It is also one draw of the planner's noise.

Both rows are from `eval <run> plan episodes=200 --device mps` on an Apple M5 at commit `31ccc6b`, the second with
`planner=random`. The other settings were the defaults: a goal 25 steps ahead, a budget of 50 steps, `seed=42`, and for
`cem` 300 samples and 30 iterations. The authors' evaluation config for TwoRoom has the same goal, budget and search.
The paper gives a goal 100 steps ahead, a budget of 150 steps and 10 iterations, so the 87% it reports is not
comparable.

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

`plan` searches with `planner=cem`. The other planners are `icem`, `mppi`, `grad` and `random`. In place of `plan`, `eval` also takes `rollout`, `state_probe`, `analysis` or `agreement`. For the settings of each, read [Evaluate and compare runs](../guides/evaluate.md).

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
