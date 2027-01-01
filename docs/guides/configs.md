# Configs and overrides

Every model is described by a YAML config. This page shows how to copy a shipped config, change its settings from the command line, name code of your own in it and train a grid of settings.

## Copy a shipped config

List the shipped configs, or copy one to a file of your own, via:

```bash
jepa-playground config                                     # list the configs and sweep grids
jepa-playground config ijepa/cifar10_IJEPA > ijepa.yaml    # copy one
```

`train` takes a file or a shipped name. To read each config in full, see [Shipped configs](../reference/configs.md).

A config has the following sections:

| Section | Sets |
| --- | --- |
| `variant` | the method to train |
| `runtime` | device, mixed precision, `torch.compile` |
| `run` | name, directory, seed, resume |
| `data` | dataset, batch size, augmentations, loader workers |
| `views` | how a batch becomes masks, augmented views or windows of frames |
| `model` | encoder, projector, predictor and their sizes |
| `loss` | prediction loss, target, regulariser |
| `optimization` | epochs, learning rate, weight decay, EMA momentum |
| `logging` | how often to log metrics and images and to save snapshots |
| `eval` | the online probe and kNN check during training (not in LeWM or V-JEPA 2-AC) |

V-JEPA 2 also has `phases` and `pretrain_checkpoint`, and V-JEPA 2-AC has `encoder_checkpoint`.

## Override a key

An override changes one setting from the command line:

```bash
jepa-playground train ijepa.yaml run.name=ijepa_mse loss.prediction=mse
```

Each override has the form `section.key=value`. If a key is given twice, the last one wins.

The key must be in the config, or be an argument of a [part you registered](add-a-part.md#signatures). For example, `optimization.learning_rate=1e-3` stops with:

```text
Unknown config key optimization.learning_rate. Keys under optimization: ema, epochs, final_lr, final_weight_decay, lr, max_steps, start_lr, warmup_fraction, weight_decay.
```

The value is read as YAML and must have the type of the value it replaces. For example, `optimization.lr=fast` stops with:

```text
optimization.lr is 0.001 (float) in the config, so it cannot be set to 'fast' (str).
```

A few details on values:

- An integer is accepted for a float, and `6.4e1` for an integer.
- `null` is accepted where the config has `null`, and for a few other keys such as `grad_clip`.
- A setting of a part you registered takes the types its argument is annotated with. For example, `margin: float | None = 1.0` takes a number or `null`. For an `int` or `float`, only `true` and `false` are refused, and the part itself stops on any other value it cannot use.
- Quote a list for the shell: `'optimization.ema=[0.99, 1.0]'`. Most lists must keep their length.

An override of a setting of a part you did not choose is also refused, with an error such as:

```text
loss.sigreg_num_slices is only used when loss.regularizer is sigreg, and it is 'none'.
```

A config file may keep such a setting, except under `views`. Otherwise it is checked the same way, against the shipped config of its `variant`. It must have every key of that config and no others, except the arguments of a part you registered, keys under `data.augmentations`, and keys under `views` when `views.type` differs.

## Use a class of your own

[`jepa-playground parts`](../reference/parts.md) lists the names each key takes. Two keys also take code from the directory you run in. `variant` takes the module of [your own method](add-a-method.md), such as `my_jepa.train`. `views.type` takes a [view maker](add-a-part.md) as `module.Class`:

```yaml
views:
  type: my_views.RandomViews
  target_share: 0.5 # an argument of its constructor
```

Note: change `views.type` in the file rather than with an override. An override would leave the old type's settings in `views`, which are refused.

## Sweep a grid

A sweep trains and evaluates every combination of a grid of settings, for each seed. As an example, `jepa-playground config ijepa/sweeps/cifar10_lr_prediction > grid.yaml` copies this grid:

```yaml
config: ijepa/cifar10_IJEPA

settings:
  optimization.lr: [1.0e-3, 3.0e-4]
  loss.prediction: [smooth_l1, mse]
  optimization.epochs: [100] # the same in every run, so not in the run names

seeds: [0, 1, 2]

eval: # what to write after `jepa-playground eval <run>`
  - probe=knn,linear
```

Print the sweep's commands, or run it, via:

```bash
jepa-playground sweep grid.yaml --print    # print the commands of the 12 runs, one run per line
jepa-playground sweep grid.yaml            # train and evaluate them, one after another
```

The first line that `--print` gives is:

```text
jepa-playground train ijepa/cifar10_IJEPA optimization.lr=0.001 loss.prediction=smooth_l1 optimization.epochs=100 run.seed=0 run.name=ijepa_cifar10_prediction=smooth_l1_lr=0.001_s0 run.resume=true && jepa-playground eval runs/ijepa_cifar10_prediction=smooth_l1_lr=0.001_s0 probe=knn,linear
```

If a sweep is interrupted, run `sweep` again. It skips finished runs and resumes a half-trained one. A failed run does not stop the others.
