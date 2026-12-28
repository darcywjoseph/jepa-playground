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
