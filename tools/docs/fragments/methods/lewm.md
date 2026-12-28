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

The table below compares the published PushT weights with a model trained here with `lewm/pusht_LeWM`, for 10 epochs and
with one seed. Both planned from the same 200 starts, all in episodes that our model did not train on. The published
weights did, as explained above.

| Weights | Trained on these episodes | Success rate | 95% interval |
| --- | --- | --- | --- |
| Published | yes | 87% | 81.6% to 91.0% |
| Our model | no | 91.5% | 86.8% to 94.6% |

Our model solved 19 episodes that the published weights did not, and they solved 10 that it did not (exact McNemar
p = 0.14). These numbers move with the planner's noise, which each device draws differently from the same seed. With
`--device cpu` the same 200 starts gave 95% for our model and 88% for the published weights, with 19 and 5 solved alone
(p = 0.007). Our model did better in both, but it is one training seed, which says little about the two recipes.

Both were scored with `eval <run> plan episodes=200` and otherwise the default settings: a goal 25 steps ahead, a budget
of 50 steps, `seed=42`, and `cem` with 300 samples and 30 iterations. The authors' evaluation config for PushT has the
same goal, budget and search. For other environments the paper gives other settings, such as 10 iterations. The dataset
is the authors' HDF5 file after `convert`. The scores were measured on the GPU of an Apple M5 at commit `c630dab`. Our
model was trained on an RTX 3090 at commit `3daede1`.

The paper reports 96% on PushT. The authors' code plans 50 episodes, with starts from the whole file. From the starts it
draws with its seed of 42, the published weights scored 90% to 98% here, over six draws of the planner's noise on the
CPU of the same Apple M5.
