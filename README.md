<h1 align="center">jepa-playground</h1>

<p align="center"><em>A toolkit for training and evaluating joint-embedding predictive architectures.</em></p>

<p align="center">
  <a href="https://github.com/darcywjoseph/jepa-playground/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/darcywjoseph/jepa-playground/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
  <a href="https://pytorch.org"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a>
  <a href="https://github.com/astral-sh/ruff"><img alt="Ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"></a>
</p>

<p align="center">
  <a href="#jepa-variants">Variants</a> ·
  <a href="#setup">Setup</a> ·
  <a href="#runs">Runs</a> ·
  <a href="#probes">Probes</a> ·
  <a href="#results">Results</a> ·
  <a href="#add-a-method">Add a method</a> ·
  <a href="#add-a-component">Add a component</a>
</p>

---

## JEPA Variants

### 1. I-JEPA — Image JEPA
**Paper:** [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243) (Assran et al., 2023)


### 2. V-JEPA — Video JEPA
**Paper:** [Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471) (Bardes et al., 2024)

### 3. V-JEPA 2
**Paper:** [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985) (Meta, 2025)

### 4. LeJEPA
**Paper:** [LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics](https://arxiv.org/abs/2511.08544) (Balestriero & LeCun, 2025)

### 5. LeWM
**Paper:** [LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels](https://arxiv.org/abs/2603.19312) (Maes et al., 2026)

An encoder and an action-conditioned predictor trained together from pixels, with SIGReg against collapse. It trains
on an HDF5 episode file; the authors publish theirs at `quentinll/lewm-pusht` on Hugging Face (a `.h5.zst` file to
decompress with `zstd -d`):

```bash
uv run python -m jepa_playground.variants.lewm.train jepa_playground/variants/lewm/configs/pusht_LeWM.yaml data.path=data/pusht_expert_train.h5
uv run python -m jepa_playground.eval runs/lewm_pusht plan env=pusht
```

The top of `jepa_playground/variants/lewm/train.py` lists where it differs from the authors' code. `from_official`
in `model.py` renames the weights of a checkpoint the authors published to this model's names.

## Repo Layout

```
jepa-playground/
├── jepa_playground/
│   ├── encoder.py, predictor.py   ViT encoder and predictor every variant builds on
│   ├── jepa.py                    the base model I-JEPA and V-JEPA share
│   ├── ema.py, losses.py, regularizers.py, targets.py
│   ├── components.py              registries of the parts a config picks by name
│   ├── config.py                  YAML configs and section.key=value overrides
│   ├── fit.py                     the training loop parts every method shares
│   ├── run.py                     run directories: config, metadata, metrics, media, checkpoints
│   ├── runtime.py                 device, mixed precision and compile settings
│   ├── world_model.py             the interface planners use to imagine and score futures
│   ├── bench.py, results.py, view.py
│   ├── data/                      image, video and episode datasets
│   ├── masking/                   block masks (I-JEPA) and tube masks (V-JEPA)
│   ├── envs/                      pusht, tworoom and toy environments
│   ├── planners/                  cem, icem, mppi, grad and a random policy
│   ├── eval/                      features, probes, diagnostics, images, world-model evaluation, latents
│   ├── viewer/                    the web viewer's server and page
│   ├── utils/
│   └── variants/                  Method and register, the registry of methods
│       ├── ijepa/                 model.py, train.py, configs/
│       ├── vjepa/                 model.py, train.py, configs/
│       ├── vjepa2/                train.py, train_ac.py, ac_predictor.py, configs/
│       ├── lejepa/                model.py, train.py, configs/
│       └── lewm/                  model.py, train.py, configs/
├── tests/
│   └── toy_method/                a complete method in one folder, see Add a method
├── pyproject.toml
└── uv.lock
```

## Setup

```bash
git clone https://github.com/darcywjoseph/jepa-playground
cd jepa-playground
uv sync
```

`uv sync` installs the package at the versions pinned in `uv.lock`, with the packages of the `envs`, `data` and
`tsne` extras and the test and lint tools. The commands below run in that environment through `uv run`. Without uv,
`pip install -e ".[envs,data,tsne]"` from the checkout installs the package and every extra.

### Overrides

Every train script takes a YAML config followed by `section.key=value` overrides. A key
must already exist in the config and the value must keep its type, down to the items of a list and the two ends of
a range, so a typo stops the run with an error. A config file of a variant the toolkit ships is checked the same way
against the shipped config, so a key it misspells or a value of the wrong type stops the run too. Under
`data.augmentations` it may list any augmentation.

```bash
uv run python -m jepa_playground.variants.ijepa.train jepa_playground/variants/ijepa/configs/cifar10_IJEPA.yaml optimization.lr=3e-4 data.fake_data=true
```

### Runs

Each training run writes to `runs/<name>/`: `config.yaml` (the config as run), `meta.json` (git commit
when the toolkit runs from its own checkout, command line, versions, device), `metrics.jsonl` (one line per log step) and `ckpt.pt`. The name comes
from `run.name` and can be used once; pick another with `run.name=...`. `run.seed` seeds the run.

`run.log_image` and `run.log_video` save a tensor as a PNG or an MP4 under `media/<kind>/` in the run directory and
add a line to `media.jsonl`. The viewer shows the latest of each kind on the run's page.

`logging.media_every` makes a training run log images every that many steps. It is off by default.

| Variant | Images |
| --- | --- |
| I-JEPA, V-JEPA, V-JEPA 2 | masks over the inputs, prediction error of each target patch, patch tokens as colour, spectrum |
| LeJEPA, LeWM | patch tokens as colour, spectrum |
| V-JEPA 2-AC | prediction error of each patch of the next frames |

Patch tokens are coloured by their first three principal components. I-JEPA and LeJEPA draw them on eight test
images, the same ones at every step, so two steps or two runs can be compared image by image. The spectrum is the
singular values and the per-dimension standard deviation of the batch's embeddings. A clip is drawn as one frame per tubelet, and V-JEPA shows
the last of its mask types. V-JEPA 2 keeps each phase's images apart, as `<phase>/<kind>`. The spectrum of a
batch smaller than the embedding has one singular value per input. The probe evaluation logs three images of the test embeddings. `projection` is their first two principal components
coloured by class, where collapse shows as a line or a dot. `tsne` lays them out with t-SNE, which shows whether
classes sit apart; it needs scikit-learn, installed by the `tsne` extra, and is left out without it. `neighbours`
shows four test inputs, each followed by the five training inputs the kNN probe finds closest, framed blue when the
class matches and orange when it does not. The functions that draw them are in `jepa_playground.eval.visualize`.

```bash
uv run python -m jepa_playground.variants.ijepa.train jepa_playground/variants/ijepa/configs/cifar10_IJEPA.yaml run.name=ijepa_lr3e-4 optimization.lr=3e-4
```

I-JEPA trains on CIFAR-10 by default; `data.dataset=cifar100` trains it on CIFAR-100, downloaded to `data/` on first use.

```bash
uv run python -m jepa_playground.variants.ijepa.train jepa_playground/variants/ijepa/configs/cifar10_IJEPA.yaml data.dataset=cifar100 run.name=ijepa_cifar100
```

### Image data

I-JEPA and LeJEPA read `data.dataset`: `cifar10`, `cifar100`, `imagenette` (all downloaded to `data.data_dir` on first
use) or `folder`, your own images. A folder holds one sub-folder per class under `train/` and under `test/` or `val/`.
Images of any size are resized and centre-cropped to `model.image_size`.

```bash
uv run python -m jepa_playground.variants.lejepa.train jepa_playground/variants/lejepa/configs/imagenette_LeJEPA.yaml data.dataset=folder data.data_dir=path/to/images run.name=lejepa_mine
```

`data.augmentations` lists the random transforms of each training image, or for the video variants each clip, in
order, with their settings. Each name is a
key of `AUGMENTATIONS` in `jepa_playground/data/images.py`. An override changes one setting:

```bash
uv run python -m jepa_playground.variants.lejepa.train jepa_playground/variants/lejepa/configs/cifar10_LeJEPA.yaml data.augmentations.gaussian_blur.p=0
```

`imagenette_LeJEPA.yaml` is the setup of the LeJEPA authors' minimal example: a ViT-S/8 on 128-pixel Imagenette.

### Episode data

`jepa_playground.data.load_episodes` opens an HDF5 episode file in the layout the LeWM datasets are published in. It
gives windows of `num_steps` steps, `frameskip` rows apart, that never cross an episode boundary: `pixels` as stored
and `action` with the `frameskip` actions of each step side by side. `split_episodes` in
`jepa_playground/data/episodes.py` holds out whole episodes. HDF5 files need the `data` extra, which `uv sync` installs.

V-JEPA 2 also saves `ckpt-pretrain.pt`. To run only the cooldown, set `pretrain_checkpoint=runs/<name>/ckpt-pretrain.pt`.

V-JEPA and V-JEPA 2 hold `data.test_fraction` (10%) of each class's Kinetics videos out of training to test on, the
same videos in every run. `data.test_fraction=0` trains on all of them and leaves the run nothing to evaluate on.

To continue an interrupted run from its last checkpoint, rerun the same command with `run.resume=true`. It ends with
the same weights and metrics as a run that was never interrupted. Only `run.dir`, `data.data_dir` and
`logging.log_every` may differ from the original command; any other change is refused. If the machine gives the run
another device than it started on, or `runtime.amp` or `runtime.compile` falls back where it did not before, the
resume goes on with a warning that its results will differ.

### Benchmark

`jepa_playground.bench` times a config's training step and its data pipeline separately.
It takes the same overrides; V-JEPA 2 configs also need `--phase pretrain` or `--phase cooldown`.

```bash
uv run python -m jepa_playground.bench jepa_playground/variants/ijepa/configs/cifar10_IJEPA.yaml --out result.json
```

### Features

`jepa_playground.eval.features` runs a trained model's target encoder over its run's images or videos, without
augmentation and on the centre clip of each video, and caches the mean-pooled features and labels as
`runs/<name>/features-<split>.pt`. It prints their spread and effective rank. V-JEPA 2 is evaluated at the clip length
of its cooldown, the phase that saves `ckpt.pt`.
Training logs the same two signs of collapse at each log step as `emb_std`, `emb_std_min` and `emb_rank`.

```bash
uv run python -m jepa_playground.eval.features runs/ijepa_cifar10 --split test
```

A checkpoint outside a run directory works too, given the config it was trained with. Nothing is cached for it.

```bash
uv run python -m jepa_playground.eval.features --checkpoint old/ijepa.pt --config old/ijepa.yaml
```

### Probes

`jepa_playground.eval` scores a run's cached train and test features with a kNN probe and
a linear probe.
It prints each test accuracy and writes `runs/<name>/result-knn.json` and `result-linear.json`.
`probe=knn` can be used to select only one.

```bash
uv run python -m jepa_playground.eval runs/ijepa_cifar10 probe=knn,linear
```

A video run works the same way. Its kNN and linear numbers come from mean-pooled features of one clip per video, so
they are not the attentive-probe numbers the V-JEPA papers report.

```bash
uv run python -m jepa_playground.eval runs/vjepa_kinetics400
```

To watch the representation while I-JEPA, V-JEPA, V-JEPA 2 or LeJEPA trains, `eval.online_probe=true` trains a linear
head beside the main loss on detached embeddings, the target encoder's or, for LeJEPA, its head's, and logs
`probe_loss` and `probe_acc` at each log step. `eval.knn_every=N` logs the kNN test accuracy as `knn_acc` every N
epochs (of each phase, for V-JEPA 2).
Neither changes the training: with the same seed, the weights and loss curve match a run without them.

```bash
uv run python -m jepa_playground.variants.ijepa.train jepa_playground/variants/ijepa/configs/cifar10_IJEPA.yaml eval.online_probe=true eval.knn_every=10
```

### Planners

`jepa_playground.planners.PLANNERS` holds four planners and a baseline by name: `cem`, `icem`, `mppi` and `grad` (AdamW on the
actions, in units of their spread). Each takes a cost function over candidate action sequences `[B, S, H, A]` and the action range, and returns
one sequence per environment `[B, H, A]`. A world model (`jepa_playground/world_model.py`) gives the cost: its
`rollout` imagines each sequence and its `cost` scores the result against a goal. The `plan` task of the
[world-model evaluation](#world-model-evaluation) uses them. `random` is a baseline, not a search: it never calls
the cost and draws each plan around the action prior, so `planner=random` gives the success rate of chance.

### Environments

`jepa_playground.envs.make(name, num_envs, seed)` returns `num_envs` copies of `pusht`, `tworoom` or `toy` behind
Gymnasium's vector API. `step` reports success as `terminated`, and `render` gives one frame per environment. `toy` is
the disc world V-JEPA 2-AC trains on. The other two are copied from [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) 0.1.1 under its MIT licence
(`jepa_playground/envs/LICENSE-stable-worldmodel`). They need the `envs` extra, which `uv sync` installs.

### World-model evaluation

`jepa_playground.eval` has three tasks for a run that trained a world model. Each writes `result-<task>.json` into
the run directory, and each uses episodes the model did not train on.

- `plan` starts each environment from a state in the data and plans towards the frame `goal_offset_steps` later. All
  environments are planned for in one batch. `success_rate` is the share of episodes in which the environment reports
  success within `eval_budget` steps. Each step is also logged to the run directory as one image of every episode's
  frame, with its distance to the goal and the planner's costs, which the viewer's Rollouts screen plays back.
- `rollout` imagines the latents that follow the recorded actions and reports the squared error against the true
  latents at each horizon (`mse_h1`, ...), beside the error of predicting no change (`copy_mse_h1`, ...).
- `state_probe` fits a ridge regression from a frame's latent to the environment's state and reports `r2` on other
  episodes.

The defaults are the settings of the [LeWM](https://github.com/lucas-maes/le-wm) evaluation: 50 episodes, a goal 25
steps ahead, a budget of 50 steps, a horizon of 5 plan steps, and CEM with 300
samples that start at the mean and spread of the data's actions (`action_prior=dataset`; `action_prior=range` starts
in the middle of the environment's action range and stays inside it). Any of them, and any setting of the planner,
can be replaced as `key=value`. A plan step holds as many environment actions as a step of the model's training
windows did (`data.frameskip`: 5 for LeWM on PushT, 1 for V-JEPA 2-AC on the toy world):

```bash
uv run python -m jepa_playground.eval runs/vjepa2_ac_toy plan env=toy episodes=10 samples=100 topk=10
uv run python -m jepa_playground.eval runs/vjepa2_ac_toy rollout
uv run python -m jepa_playground.eval runs/vjepa2_ac_toy state_probe env=toy
```

A variant can be evaluated this way when the method it registers has `load_world_model(config, checkpoint, device)`
and `held_out_episodes(config, num_steps, frameskip)`.

`jepa_playground.eval.latents` encodes every frame of some held-out episodes and caches the latents, averaged over
tokens, as `runs/<name>/latents.pt`, each beside the state, action, episode and step of its frame. A fifth of the
episodes are marked for testing whatever is later fitted on the others. It prints the latents' spread and effective
rank:

```bash
uv run python -m jepa_playground.eval.latents runs/vjepa2_ac_toy episodes=200
```

The `analysis` task uses those latents (extracting them if needed) and writes `runs/<name>/analysis.json` for the
viewer's Latent analysis screen. It fits a ridge regression per state entry on the train episodes and stores the predicted and true state of
up to `frames=2000` test frames, their first three principal components and the variance ratio of every component.
`result-analysis.json` holds `r2` per entry and averaged, the effective rank and `top3_variance`:

```bash
uv run python -m jepa_playground.eval runs/vjepa2_ac_toy analysis env=toy
```

### Results

`jepa_playground.results` prints a table of the result files in the run directories you give it. Runs that differ
only in their `run` section, such as the seed, or in settings that cannot change a result (`data.data_dir`,
`logging.log_every`), become one row with the mean, standard deviation and 95% confidence half-width of each metric.
Bench results from different hardware stay in separate rows.

```bash
uv run python -m jepa_playground.results runs/*
```

### Viewer

`jepa_playground.view` serves a web page for a directory of runs: the list of runs with their curves, and a page for
each run that follows `metrics.jsonl` and `media.jsonl` while the run trains. Rollouts plays back a run's last `plan`
evaluation, every episode at once or one with its distance to the goal and the planner's cost, also while the
evaluation is still running. Latent analysis shows a world model's `analysis` output: held-out frames placed by the
state probe or on the first three principal components, the variance spectrum and a table of numbers, with up to five
other models of the same environment beside it. Compare overlays one metric for the runs
you tick, lists the config keys they differ on, and shows the results table with its 95% intervals. Runs whose configs
differ only in their `run` section or in `data.data_dir` and `logging.log_every` count as seeds of one experiment and can be drawn as a mean with a band of one
standard deviation. It only reads, listens on this machine only, and needs nothing installed beyond the package. On a remote machine, forward the port over SSH and open the address it prints.

```bash
uv run python -m jepa_playground.view runs/
```

## Add a method

A method is one folder with a train module and a config. `tests/toy_method/` is a complete one in about 80 lines, and
`tests/test_toy_method.py` runs it through every tool below.

1. Write a train module with three functions:
   - `build(config, device, phase=None)` returns the model, its optimiser and the training loader.
   - `training_step(model, batch, step)` returns a dict of scalars. `"loss"` is the one to backpropagate.
   - `load_split(config, split, phase=None)` returns the `train` or `test` data with labels and no augmentation.
     Leave it out if the data has no labels; the method then trains and benchmarks but cannot be probed.

   Register them under the variant name at the end of the module, as every shipped method does:
   `variants.register(name, variants.Method(build, training_step, load_split))`. mypy checks each function against
   what the shared tools call.
2. Give the model an `encode(inputs)` method that returns tokens of shape `[B, N, D]` for unmasked inputs.
3. Write the training loop in the same module with the helpers in `jepa_playground/fit.py`. `start` starts the run
   directory, and `steps(config, path, loader, parts, device)` yields `(epoch, step, batch)` with the batch on the
   device: it resumes from the run's checkpoint, seeds each epoch and saves the state of each of `parts`, such as
   `{"model": model, "optimizer": optimizer}`, after it. `optimize` runs `training_step` and takes the optimiser step,
   as `jepa_playground.bench` does. Log a record with `run.log`. `main` calls `fit.main(__doc__, train)`, which reads
   the config and overrides, refuses a setting that cannot work in one line and trains; a method with settings of its
   own to refuse passes a `check(config)` as well.
4. Write a config with a top-level `variant` key and the `runtime`, `run`, `data` and `optimization` sections the toy
   config has. A method inside `jepa_playground/variants/` is found by its name. One outside it, like the toy, is
   registered under the import path of its train module and its config's `variant` is that path, so the shared tools
   can import it.

The method then works with the shared tools, with no other file edited:

```bash
uv run python -m tests.toy_method.train tests/toy_method/config.yaml
uv run python -m jepa_playground.bench tests/toy_method/config.yaml
uv run python -m jepa_playground.eval runs/toy
uv run python -m jepa_playground.results runs/toy
```

## Add a component

A component is a part a method picks by name in its config. The registries are in `jepa_playground/components.py`
and `jepa_playground/targets.py`.

| Config key | Registry | What to write |
|---|---|---|
| `model.encoder` | `ENCODERS` | a module whose `forward(x, keep_idx=None)` returns tokens `[B, N, D]`, with a `grid_size` |
| `model.predictor` | `PREDICTORS` | a module whose `forward(context, context_idx, target_idx)` returns `[B, M, D]` |
| `loss.prediction` | `PREDICTION_LOSSES` | a function of `(prediction, target)` that returns a scalar |
| `loss.target` | `TARGETS` | a `Target` that says whether the target encoder is a copy and whether it gets a gradient |
| `loss.regularizer` | `REGULARIZERS` | a function of `(embeddings [N, D], step)` that returns a scalar |

1. Write the part beside the ones that exist, for example a new function in `jepa_playground/regularizers.py`.
2. Add one line to its registry that maps a name to it.
3. Pick it with an override:

```bash
uv run python -m jepa_playground.variants.ijepa.train jepa_playground/variants/ijepa/configs/cifar10_IJEPA.yaml loss.target=stopgrad loss.regularizer=sigreg
```

An override of a setting that only a part the config did not choose uses is refused, because it would change
nothing: `optimization.ema` only with `loss.target=ema`, `loss.regularizer_weight` only with a regulariser, and
`loss.sigreg_projections` only with `sigreg`. A part with settings of its own adds them to `USED_ONLY_BY` in
`jepa_playground/components.py`.

---

## Other Resources

- [LeCun's paper on world models](https://openreview.net/pdf?id=BZ5a1r-kVsf)
- [I-JEPA blog post](https://ai.meta.com/blog/yann-lecun-ai-model-i-jepa/)
- [V-JEPA blog post](https://ai.meta.com/blog/v-jepa-yann-lecun-ai-model-video-joint-embedding-predictive-architecture/)
