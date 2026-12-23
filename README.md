<h1 align="center">jepa-playground</h1>

<p align="center"><em>A toolkit for training and evaluating joint-embedding predictive architectures.</em></p>

<p align="center">
  <a href="https://github.com/darcywjoseph/jepa-playground/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/darcywjoseph/jepa-playground/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/darcywjoseph/jepa-playground/actions/workflows/ci.yml"><img alt="Coverage" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/darcywjoseph/jepa-playground/badges/coverage.json"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
  <a href="https://pytorch.org"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a>
  <a href="https://github.com/astral-sh/ruff"><img alt="Ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"></a>
</p>

<p align="center">
  <a href="#installation"><b>Installation</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#methods"><b>Methods</b></a> ·
  <a href="#components"><b>Components</b></a> ·
  <a href="#evaluation"><b>Evaluation</b></a> ·
  <a href="#viewer"><b>Viewer</b></a> ·
  <a href="#environments"><b>Environments</b></a> ·
  <a href="#data"><b>Data</b></a>
</p>

---

`jepa-playground` can be used to train and evaluate JEPA models from the command line. It contains six methods from literature, each is defined in a single YAML config. The config designates the encoder, predictor, loss, target and regulariser. Any component can be swapped out with a command-line override and comparison between runs is easy.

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

`jepa-playground config` lists every shipped config.

## Methods

| Method | Paper | Trains on | Config |
| --- | --- | --- | --- |
| I-JEPA | [Assran et al., 2023](https://arxiv.org/abs/2301.08243) | CIFAR-10, CIFAR-100, Imagenette, your own images | `ijepa/cifar10_IJEPA` |
| V-JEPA | [Bardes et al., 2024](https://arxiv.org/abs/2404.08471) | Kinetics-400 | `vjepa/kinetics400_VJEPA` |
| V-JEPA 2 | [Assran et al., 2025](https://arxiv.org/abs/2506.09985) | Kinetics-400 | `vjepa2/kinetics400_VJEPA2` |
| V-JEPA 2-AC | [Assran et al., 2025](https://arxiv.org/abs/2506.09985) | a toy control environment | `vjepa2/toy_VJEPA2_AC` |
| LeJEPA | [Balestriero & LeCun, 2025](https://arxiv.org/abs/2511.08544) | CIFAR-10, Imagenette, your own images | `lejepa/cifar10_LeJEPA`, `lejepa/imagenette_LeJEPA` |
| LeWM | [Maes et al., 2026](https://arxiv.org/abs/2603.19312) | PushT episodes | `lewm/pusht_LeWM` |

Note the shipped configs are sized for one GPU or a laptop, not for the papers' full-scale runs.

## Components

A config can be used to pick each part of the model.

| Config key | Choices |
| --- | --- |
| `model.encoder` | `vit`, `vit_rope` |
| `model.predictor` | `transformer`, `transformer_rope` |
| `loss.prediction` | `smooth_l1`, `l1`, `mse` |
| `loss.target` | `ema`, `stopgrad`, `none` |
| `loss.regularizer` | `none`, `sigreg`, `vicreg` |

They can be changed with an override. For example, this trains I-JEPA with no EMA target encoder and SIGReg against collapse:

```bash
jepa-playground train ijepa.yaml run.name=ijepa_sigreg loss.target=stopgrad loss.regularizer=sigreg
```

To add a part of your own, write it beside the existing ones and add one line to its registry in [`components.py`](jepa_playground/components.py). To add a whole method, copy [`tests/toy_method/`](tests/toy_method), a complete method in about 80 lines that works with every command here.

## Evaluation

`jepa-playground eval <run> [task]` writes a result file into the run directory.

| Task | Reports |
| --- | --- |
| `probe=knn,linear` (default) | kNN and linear probe accuracy on frozen features |
| `plan` | how often planning reaches a goal taken from held-out episodes |
| `rollout` | error of imagined latents at each horizon, beside a no-change baseline |
| `state_probe` | R² of a ridge regression from latent to environment state |
| `analysis` | state probes and PCA of the latents, for the viewer |

World Models also get the below eval metrics (i.e. LeWM or V-JEPA 2-AC):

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

## Viewer

```bash
jepa-playground view runs/
```

<p align="center">
  <img src="docs/assets/viewer-compare.png" alt="The viewer's Compare screen with two I-JEPA experiments averaged over three seeds" width="100%">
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
<td align="center"><img src="docs/assets/pusht.gif" width="200"/><br><code>pusht</code></td>
<td align="center"><img src="docs/assets/tworoom.gif" width="200"/><br><code>tworoom</code></td>
</tr>
<tr>
<td align="center"><img src="docs/assets/cube.gif" width="200"/><br><code>cube</code></td>
<td align="center"><img src="docs/assets/scene.gif" width="200"/><br><code>scene</code></td>
</tr>
</table>
</div>

Environment steps per second on one core, 16 copies stepped together. "Rendering" also draws the 224 x 224 image of each step, as collecting data and planning do.

| Environment | RTX 5090<br>[no rendering] | RTX 5090<br>[rendering] | Apple M5<br>[no rendering] | Apple M5<br>[rendering] |
|---|---|---|---|---|
| `pusht` | 5,300 | 450 | 22,000 | 1,400 |
| `tworoom` | 10,300 | 530 | 60,600 | 1,200 |
| `reacher` | 35,600 | 2,900 | 118,500 | 1,900 |
| `cube` | 1,200 | 770 | 3,900 | 230 |
| `scene` | 870 | 560 | 2,600 | 210 |

The RTX 5090 machine runs Linux on an AMD EPYC 7V13. Physics runs on the CPU, and on Linux the MuJoCo environments (`reacher`, `cube`, `scene`) render on the GPU. Its `tworoom` figures are with `OMP_NUM_THREADS=1`; on a machine with many cores it renders far slower without it. One LeWM training step at batch size 128 takes 168 ms on an RTX 4090 and 106 ms on an RTX 5090.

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

## Questions

Open an [issue](https://github.com/darcywjoseph/jepa-playground/issues).
