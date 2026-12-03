# jepa-playground
This repo serves as a playground for me to explore and implement a variety of jepa variants in an attempt to understand.

All code handwritten by refering to the papers below and their associated code bases.

## JEPA Variants

### 1. I-JEPA — Image JEPA
**Paper:** [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243) (Assran et al., 2023)


### 2. V-JEPA — Video JEPA
**Paper:** [V-JEPA: Latent Video Prediction for Visual Representation Learning](https://arxiv.org/abs/2404.08471) (Bardes et al., 2024)

### 3. V-JEPA 2
**Paper:** [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985) (Meta, 2025)

## Repo Layout

```
jepa-playground/
├── jepa_playground/
│   ├── encoder.py
│   ├── predictor.py
│   ├── ema.py
│   ├── masking/
│   │   ├── block.py
│   │   └── tube.py
│   └── variants/
│       ├── ijepa/
│       │   ├── model.py
│       │   └── train.py
│       ├── vjepa/
│       │   ├── model.py
│       │   └── train.py
│       └── vjepa2/
│           ├── model.py
│           └── train.py
├── tests/
├── experiments/
├── reference/
└── pyproject.toml
```
## Shared Architecture (`jepa_playground/`)

All variants share a common skeleton.

```
jepa_playground/
├── encoder.py
├── predictor.py
├── ema.py
└── masking/
    ├── block.py
    └── tube.py
```

## Setup

```bash
uv sync
uv run *
```

### Overrides

Every train script and `plan.py` takes a YAML config followed by `section.key=value` overrides. A key
must already exist in the config and the value must keep its type, so a typo stops the run with an error.

```bash
uv run python -m jepa_playground.variants.ijepa.train jepa_playground/variants/ijepa/configs/cifar10_IJEPA.yaml optimization.lr=3e-4 data.fake_data=true
```

### Runs

Each training run writes to `runs/<name>/`: `config.yaml` (the config as run), `meta.json` (git commit,
command line, versions, device), `metrics.jsonl` (one line per log step) and `ckpt.pt`. The name comes
from `run.name` and can be used once; pick another with `run.name=...`. `run.seed` seeds the run.

```bash
uv run python -m jepa_playground.variants.ijepa.train jepa_playground/variants/ijepa/configs/cifar10_IJEPA.yaml run.name=ijepa_lr3e-4 optimization.lr=3e-4
```

V-JEPA 2 also saves `ckpt-pretrain.pt`. To run only the cooldown, set `pretrain_checkpoint=runs/<name>/ckpt-pretrain.pt`.

To continue an interrupted run from its last checkpoint, rerun the same command with `run.resume=true`. It ends with
the same weights and metrics as a run that was never interrupted. Only `run.dir`, `data.data_dir` and
`logging.log_every` may differ from the original command; any other change is refused.

### Benchmark

`jepa_playground.bench` times a config's training step and its data pipeline separately.
It takes the same overrides; V-JEPA 2 configs also need `--phase pretrain` or `--phase cooldown`.

```bash
uv run python -m jepa_playground.bench jepa_playground/variants/ijepa/configs/cifar10_IJEPA.yaml --out result.json
```

---

## Other Resources

- [LeCun's paper on world models](https://openreview.net/pdf?id=BZ5a1r-kVsf)
- [I-JEPA blog post](https://ai.meta.com/blog/yann-lecun-ai-model-i-jepa/)
- [V-JEPA blog post](https://ai.meta.com/blog/v-jepa-yann-lecun-ai-model-video-joint-embedding-predictive-architecture/)
