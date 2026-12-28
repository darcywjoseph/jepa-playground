<h1 align="center">jepa-playground</h1>

<p align="center"><em>A toolkit for training and evaluating joint-embedding predictive architectures.</em></p>

<p align="center">
  <a href="https://github.com/darcywjoseph/jepa-playground/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/darcywjoseph/jepa-playground/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/darcywjoseph/jepa-playground/actions/workflows/ci.yml"><img alt="Coverage" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/darcywjoseph/jepa-playground/badges/coverage.json"></a>
  <a href="https://darcywjoseph.github.io/jepa-playground/"><img alt="Docs" src="https://img.shields.io/badge/docs-online-blue"></a>
  <a href="https://pypi.org/project/jepa-playground/"><img alt="PyPI" src="https://img.shields.io/pypi/v/jepa-playground"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <a href="https://github.com/darcywjoseph/jepa-playground/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
  <a href="https://pytorch.org"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a>
  <a href="https://github.com/astral-sh/ruff"><img alt="Ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"></a>
</p>

<p align="center">
  <a href="#installation"><b>Installation</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#components"><b>Components</b></a> ·
  <a href="#methods"><b>Methods</b></a> ·
  <a href="#evaluation"><b>Evaluation</b></a> ·
  <a href="#viewer"><b>Viewer</b></a> ·
  <a href="#environments"><b>Environments</b></a> ·
  <a href="#data"><b>Data</b></a>
</p>

---

`jepa-playground` can be used to train and evaluate JEPA models from the command line. It contains six methods from literature, each is defined in a single YAML config. The config designates the encoder, predictor, loss, target and regulariser. Components can be swapped out with a command-line override and comparison between runs is easy.

## Installation

```bash
pip install jepa-playground                  # training, probes and the viewer
pip install 'jepa-playground[envs,data]'     # + PushT and TwoRoom environments, Lance episode files
pip install 'jepa-playground[envs,mujoco]'   # + Reacher, Cube and Scene (Python 3.11 or 3.12)
```

From source:

```bash
git clone https://github.com/darcywjoseph/jepa-playground
cd jepa-playground
uv sync
```

Runs on CUDA, Apple silicon (MPS) and CPU. Python 3.11 or later.

## Quick start

```bash
jepa-playground config ijepa/cifar10_IJEPA > ijepa.yaml    # copy a shipped config
jepa-playground train ijepa.yaml                            # CIFAR-10 downloads on first use
jepa-playground eval runs/ijepa_cifar10                     # kNN and linear probes
jepa-playground view runs/                                  # open the viewer
```

Training writes everything to `runs/ijepa_cifar10/`: the config, metrics, a checkpoint, and the commit and versions it ran with.

`jepa-playground config` lists every shipped config and sweep grid.

## Components

A config can be used to pick each part of the model. These are the main ones, and `jepa-playground parts` lists them all with the methods each is for.

| Config key | Choices |
| --- | --- |
| `model.encoder` | `vit`, `vit_rope` |
| `model.predictor` | `none`, `transformer`, `transformer_rope`, `causal_adaln`, `block_causal` |
| `loss.prediction` | `smooth_l1`, `l1`, `mse` |
| `loss.target` | `ema`, `stopgrad`, `backprop` |
| `loss.regularizer` | `none`, `sigreg`, `vicreg` |

They can be changed with an override. For example, this trains I-JEPA with the paper's MSE loss in place of the official code's smooth L1:

```bash
jepa-playground train ijepa.yaml run.name=ijepa_mse loss.prediction=mse
```

`jepa-playground sweep` trains and evaluates every combination of a grid of settings and seeds.

To add a part of your own, write it beside the existing ones and add one line to its registry, which [`components.py`](https://github.com/darcywjoseph/jepa-playground/blob/main/jepa_playground/components.py) lists by config key. To add a whole method, run `jepa-playground new my_jepa`, which copies a small working JEPA for you to change.

## Methods

| Method | Paper | Trains on | Config |
| --- | --- | --- | --- |
| I-JEPA | [Assran et al., 2023](https://arxiv.org/abs/2301.08243) | CIFAR-10, CIFAR-100, Imagenette, your own images | `ijepa/cifar10_IJEPA` |
| V-JEPA | [Bardes et al., 2024](https://arxiv.org/abs/2404.08471) | Kinetics-400 | `vjepa/kinetics400_VJEPA` |
| V-JEPA 2 | [Assran et al., 2025](https://arxiv.org/abs/2506.09985) | Kinetics-400 | `vjepa2/kinetics400_VJEPA2` |
| V-JEPA 2-AC | [Assran et al., 2025](https://arxiv.org/abs/2506.09985) | a toy control environment | `vjepa2/toy_VJEPA2_AC` |
| LeJEPA | [Balestriero & LeCun, 2025](https://arxiv.org/abs/2511.08544) | CIFAR-10, CIFAR-100, Imagenette, your own images | `lejepa/cifar10_LeJEPA`, `lejepa/imagenette_LeJEPA` |
| LeWM | [Maes et al., 2026](https://arxiv.org/abs/2603.19312) | PushT, TwoRoom, Reacher, Cube and Scene episodes | `lewm/pusht_LeWM` |

Note the shipped configs are sized for one GPU or a laptop, not for the papers' full-scale runs.

## Evaluation

`jepa-playground eval <run> [task]` writes a result file into the run directory.

| Task | Reports |
| --- | --- |
| `probe=knn,linear` (default) | kNN and linear probe accuracy on frozen features |
| `plan` | how often planning reaches a goal taken from held-out episodes |
| `rollout` | error of imagined latents at each horizon, beside a no-change baseline |
| `state_probe` | R² of a ridge regression from latent to environment state |
| `analysis` | state probes and PCA of the latents, how close they are to a standard normal, and how well they match the environment's state, for the viewer |
| `agreement other=<run>` | how far the latents of two runs agree on the same held-out frames, up to the order and sign of dimensions, a rotation or a linear map |

The last five tasks need a world model (i.e. LeWM or V-JEPA 2-AC). `plan` can use any of these planners:

| Planner | Type |
| --- | --- |
| `cem` | Sampling |
| `icem` | Sampling |
| `mppi` | Sampling |
| `grad` | Gradient (AdamW on the actions) |
| `random` | Baseline, no search |

```bash
jepa-playground results runs/*      # one table, averaged over runs that differ only by seed
jepa-playground bench ijepa.yaml    # time the training step and the data loader separately
```

With `logging.snapshot_every` set, training also keeps snapshots of the weights. `jepa-playground eval <run> checkpoint=all` evaluates each one, and `jepa-playground results runs/*/snapshots` shows the results by training step.

## Viewer

```bash
jepa-playground view runs/
```

<p align="center">
  <img src="https://raw.githubusercontent.com/darcywjoseph/jepa-playground/main/docs/assets/viewer-compare.png" alt="The viewer's Compare screen with I-JEPA averaged over three seeds" width="100%">
</p>

```view``` command launches an html page for the run directory. It also follows a run while it trains.

| Screen | Shows |
| --- | --- |
| Runs | all runs with loss curves + a page per run with relevant metrics |
| Compare | compare metrics for the chosen runs. Seeds of one experiment can be combined as a mean of seeds |
| Rollouts | planning evaluation played back |
| Latent analysis | analyse a world model's latent space on held-out frames |

## Environments

<div align="center">
<table>
<tr>
<td align="center"><img src="https://raw.githubusercontent.com/darcywjoseph/jepa-playground/main/docs/assets/pusht.gif" width="200"/><br><code>pusht</code></td>
<td align="center"><img src="https://raw.githubusercontent.com/darcywjoseph/jepa-playground/main/docs/assets/tworoom.gif" width="200"/><br><code>tworoom</code></td>
<td align="center"><img src="https://raw.githubusercontent.com/darcywjoseph/jepa-playground/main/docs/assets/reacher.gif" width="200"/><br><code>reacher</code></td>
</tr>
<tr>
<td align="center"><img src="https://raw.githubusercontent.com/darcywjoseph/jepa-playground/main/docs/assets/cube.gif" width="200"/><br><code>cube</code></td>
<td align="center"><img src="https://raw.githubusercontent.com/darcywjoseph/jepa-playground/main/docs/assets/scene.gif" width="200"/><br><code>scene</code></td>
<td></td>
</tr>
</table>
</div>

Steps per second on one CPU core, without and with rendering each step's image:

| Environment | RTX 5090*<br>[no rendering] | RTX 5090*<br>[rendering] | Apple M5<br>[no rendering] | Apple M5<br>[rendering] |
|---|---|---|---|---|
| `pusht` | 12,300 | 670 | 32,000 | 1,380 |
| `tworoom` | 85,400 | 1,280 | 207,000 | 2,420 |
| `reacher` | 58,800 | 4,200 | 118,500 | 1,900 |
| `cube` | 1,800 | 1,100 | 3,900 | 230 |
| `scene` | 1,200 | 840 | 2,600 | 210 |

\* with an AMD EPYC 9554 CPU, in a container limited to a share of its cores.

```bash
jepa-playground bench-env cube    # measure it on your machine
```


## Data

| Dataset | How to get it |
| --- | --- |
| CIFAR-10, CIFAR-100, Imagenette | downloaded to `data/` on first use |
| Your own images | `data.dataset=folder`, with one sub-folder per class under `train/` and `test/` |
| Kinetics-400 | download `train.csv` and any number of the `tar.gz` parts from the [CVDF mirror](https://github.com/cvdfoundation/kinetics-dataset) into `data/kinetics400/` and `data/kinetics400/targz/` |
| PushT episodes | download the `pusht_expert_train.lance` folder from [`galilai-group/lewm-pusht`](https://huggingface.co/datasets/galilai-group/lewm-pusht) and point `data.path` at it |
| Other episodes | record them with `jepa-playground collect`, or turn a stable-worldmodel HDF5 file into Lance with `jepa-playground convert` |

## Questions

Open an [issue](https://github.com/darcywjoseph/jepa-playground/issues).
