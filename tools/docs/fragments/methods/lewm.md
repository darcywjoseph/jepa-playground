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
