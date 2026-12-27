# jepa-playground

`jepa-playground` is a toolkit for training and evaluating joint-embedding predictive architectures (JEPAs).

Core functionality includes:

- Composing a JEPA in a YAML config from general parts: views, encoder, predictor, target, loss and regulariser.
- Adding a part or a method of your own, then training and evaluating it with the same commands.
- Analysing runs in a local viewer: curves, collapse diagnostics, planning rollouts and latent spaces.

For convenience we also ship published methods, such as V-JEPA and LeJEPA, composed of the same general parts.

## Install

```bash
pip install jepa-playground                  # training, probes and the viewer
pip install 'jepa-playground[envs,data]'     # + PushT and TwoRoom, Lance episode files
pip install 'jepa-playground[envs,mujoco]'   # + Reacher, Cube and Scene
```

Python 3.11 or later is required. The `mujoco` extra requires 3.11 or 3.12.

`jepa-playground` runs on CUDA, MPS (Apple silicon) or CPU.

## Further reading

- [Train and compare two small models](quickstart.md)
- Build: [compose a model](guides/compose.md), [add a part](guides/add-a-part.md) or [add a method](guides/add-a-method.md)
- Analyse: [all the analysis tools](analysis.md), [the viewer](guides/viewer.md), [evaluation](guides/evaluate.md) and [the metrics](metrics.md)
- Run: [configs](guides/configs.md), [runs](guides/runs.md) and [data](guides/data.md)
- [Environments](environments/pusht.md), [shipped methods](methods/ijepa.md) and [commands](reference/commands.md)
