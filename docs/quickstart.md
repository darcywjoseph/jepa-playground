# Quick start

In the following, we walk through using `jepa-playground` to train two small JEPAs that differ in how they avoid collapse, then compare them.

This uses 512 random images, needs no GPU and downloads nothing.

## Train a model

Train our first model via the below CLI command:

```bash
jepa-playground train ijepa/cifar10_IJEPA run.name=ema data.fake_data=true \
    runtime.device=cpu optimization.epochs=10 logging.log_every=5
```

- `ijepa/cifar10_IJEPA` is a shipped config, I-JEPA on CIFAR-10. Every parameter used after this overrides a setting of this config.
- `run.name=ema` saves the run in `runs/ema`.
- `data.fake_data=true` uses random images in place of CIFAR-10.
- `runtime.device=cpu` trains on the CPU.
- `optimization.epochs=10` trains for 10 epochs.
- `logging.log_every=5` prints a line every 5 steps.

This should take under a minute and will print the below:

```text
device cpu, 2 steps per epoch, 20 steps, 1 warmup steps
epoch 0 step 0 loss 0.4593 lr 1.00e-04 wd 0.040 prediction_loss 0.4593
...
epoch 7 step 15 loss 0.1347 lr 1.62e-04 wd 0.347 prediction_loss 0.1347
...
saved runs/ema/ckpt.pt
```

## Swap two parts

Now we can train a second model. Here we will swap out two parts of the first. The first model predicts the output of an EMA copy of its encoder. The second uses the encoder itself without gradient (`loss.target=stopgrad`) and adds the SIGReg penalty (`loss.regularizer=sigreg`):

```bash
jepa-playground train ijepa/cifar10_IJEPA run.name=sigreg data.fake_data=true \
    runtime.device=cpu optimization.epochs=10 logging.log_every=5 \
    loss.target=stopgrad loss.regularizer=sigreg
```

```text
...
epoch 7 step 15 loss 2.1166 lr 1.62e-04 wd 0.347 prediction_loss 0.3256 regularizer_loss 35.8199
...
saved runs/sigreg/ckpt.pt
```

## Model comparison

We can now run evals on each of the models and then compare the two to see the impact of the parameters we have changed:

```bash
jepa-playground eval runs/ema
jepa-playground eval runs/sigreg
jepa-playground results runs/ema runs/sigreg
```

```text
regularizer  target    kind    metric        n  mean     std  ±95%
none         ema       knn     accuracy      1  0.334    -    -
none         ema       linear  accuracy      1  0.3496   -    -
...
sigreg       stopgrad  knn     accuracy      1  0.3301   -    -
sigreg       stopgrad  linear  accuracy      1  0.5371   -    -
...
```

Note: these values mean nothing, as the labels are random and the test images are the training images in this example. For a proper evaluation, train on a real dataset, as in [Train on CIFAR-10](#train-on-cifar-10) below. The probes are then fitted on its training split and scored on its test split.

```bash
jepa-playground view runs/    # opens the browser-based viewer tool
```

Open [Compare](guides/viewer.md#compare). "Config differences" lists the two keys you changed. RankMe, a [collapse diagnostic](metrics.md#collapse), ends at 4.48 for `ema` and 25.6 for `sigreg`. On random images that does not rank the two.

## Train on CIFAR-10

You will likely want to train on real datasets to get meaningful numbers.

To train on CIFAR-10, which the first command downloads to `data/`:

```bash
jepa-playground train ijepa/cifar10_IJEPA
jepa-playground train ijepa/cifar10_IJEPA run.name=ijepa_sigreg \
    loss.target=stopgrad loss.regularizer=sigreg
jepa-playground eval runs/ijepa_cifar10
jepa-playground eval runs/ijepa_sigreg
jepa-playground view runs/
```

To read about further part swaps that can be made out of the box, read [Compose a model from parts](guides/compose.md).
