# Runs

Each call to `train` writes a run directory. This page covers its files, resuming, snapshots and the versions a run records.

`train` writes to `<run.dir>/<run.name>`, which is `runs/ijepa_cifar10` for the shipped I-JEPA config. If that directory already holds a run that trained, `train` stops:

```text
runs/ijepa_cifar10 already holds a run. Pick another name, e.g. run.name=<other>, or resume it with run.resume=true.
```

## Run directory

A run directory holds the following files:

| File | Holds |
| --- | --- |
| `config.yaml` | the config with its overrides applied |
| `meta.json` | the commit, command line, versions and device |
| `metrics.jsonl` | one JSON record per logged step |
| `ckpt.pt` | weights, optimiser state, step and config, replaced after each epoch |
| `ckpt-pretrain.pt` | the same for the first phase of V-JEPA 2 |
| `snapshots/` | weights kept from earlier epochs |
| `media/`, `media.jsonl` | images for the viewer, and their index |
| `result-<kind>.json` | an [evaluation result](../reference/result-files.md) |
| `features-train.pt`, `features-test.pt` | encoder features, cached by the probes |
| `latents.pt`, `analysis.json` | a world model's latents and their analysis, from `eval <run> analysis` |

## Resume

To resume a stopped run, repeat the command with `run.resume=true`:

```bash
jepa-playground train ijepa.yaml run.resume=true
```

For example, a run with 8 steps per epoch, stopped in its second epoch and resumed, prints:

```text
device mps, 8 steps per epoch, 320 steps, 16 warmup steps
resuming runs/stop/ckpt.pt after epoch 0, at step 8
epoch 1 step 8 loss 0.3060 lr 5.50e-04 wd 0.041 prediction_loss 0.3060
...
```

Training restarts from the last finished epoch, and metrics logged after it are dropped. Without a checkpoint, the run starts again from step 0.

The config must match the run's `config.yaml`, so repeat every override. For example, a changed learning rate stops with:

```text
run.resume=true needs the config runs/stop started with, but optimization.lr differs from it.
```

Note: `optimization.epochs` counts as a change too, so a finished run cannot be extended.

The following keys may change on resume: `run.dir`, `data.data_dir`, `data.num_workers`, `eval.knn_every`, everything under `runtime`, and everything under `logging`. The folder of `data.path` may change, but not the file name. A different device, `amp` or `compile` logs a warning, because the run will not end as an uninterrupted one would. Changing `data.num_workers` from 0 to 1 or more, or back to 0, also changes how the run ends, but logs no warning.

## Keep snapshots

`ckpt.pt` holds only the latest weights. To keep earlier ones, save them every N epochs and after the last step:

```bash
jepa-playground train ijepa.yaml logging.snapshot_every=50
```

Each is `snapshots/<step>.pt`, such as `snapshots/00000008.pt`, or `snapshots/<phase>-<step>.pt` for V-JEPA 2. It has no optimiser state, so training cannot resume from it.

Evaluate the snapshots and list their results by step via:

```bash
jepa-playground eval runs/ijepa_cifar10 checkpoint=all    # evaluate every snapshot
jepa-playground results runs/ijepa_cifar10/snapshots      # the results by step
```

The results of a snapshot go to `snapshots/<step>/`.

## Imported weights

`import` makes a run directory from weights that the authors of a method publish, without training. LeWM is the only shipped method that has it:

```bash
jepa-playground import lewm/pusht_LeWM downloads/lewm-pusht run.name=lewm_pusht_published
```

[LeWM](../methods/lewm.md#import-the-published-weights) says where to get the weights and which episodes they were trained on.

The directory holds `config.yaml`, `meta.json` and `ckpt.pt`. There is no `metrics.jsonl` and no optimiser state, so training cannot continue from it. The following entries differ from those of a trained run:

| File | Entry | Holds |
| --- | --- | --- |
| `config.yaml` | `imported_from` | the name of the folder the weights came from. It keeps `results` from averaging the import with a run trained on the same settings |
| `meta.json` | `trained_on_held_out_episodes` | `true` if the weights were trained on episodes that `eval` holds out, absent otherwise |
| `ckpt.pt` | `epoch` | `null`, because the weights do not say how many epochs they were trained for |
| `ckpt.pt` | `step` | the training steps that the batch norm of the weights counted |

The `optimization` section of `config.yaml` is that of the config you gave. It does not say how the weights were trained.

## Commit and versions

Each run records its code version and machine in `meta.json`. Part of one:

```json
{
  "git_commit": "cf1bd1489bed1443d195ff03980860547a15e186",
  "git_dirty": true,
  "jepa_playground": "0.1.0",
  "python": "3.12.13",
  "torch": "2.14.0",
  "device": "mps",
  "device_name": "Apple M5"
}
```

It also has the platform, the start time, the command line and the runtime settings in effect. The commit is that of the toolkit's checkout, and `null` for an installed package. `git_dirty` counts untracked files. Each resume adds an entry under `resumes`.
