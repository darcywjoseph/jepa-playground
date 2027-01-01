# Quick start

In the following, we walk through using `jepa-playground` to train two small JEPAs that differ in their prediction loss, then compare them.

This uses 512 random images, needs no GPU and downloads nothing.

## Train a model

Train our first model via the below CLI command:

```bash
jepa-playground train ijepa/cifar10_IJEPA run.name=smooth_l1 data.fake_data=true \
    runtime.device=cpu optimization.epochs=10 logging.log_every=5
```

- `ijepa/cifar10_IJEPA` is a shipped config, I-JEPA on CIFAR-10. Every parameter used after this overrides a setting of this config.
- `run.name=smooth_l1` saves the run in `runs/smooth_l1`. This model trains with the shipped prediction loss, smooth L1.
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
saved runs/smooth_l1/ckpt.pt
```

## Swap a part

Now we can train a second model. Here we will swap out one part of the first. The first model scores its predictions with smooth L1, as the official code does. The second uses the mean squared error of the paper (`loss.prediction=mse`):

```bash
jepa-playground train ijepa/cifar10_IJEPA run.name=mse data.fake_data=true \
    runtime.device=cpu optimization.epochs=10 logging.log_every=5 \
    loss.prediction=mse
```

```text
...
epoch 7 step 15 loss 0.2949 lr 1.62e-04 wd 0.347 prediction_loss 0.2949
...
saved runs/mse/ckpt.pt
```

The two losses are on different scales, so do not compare the models by them.

## Model comparison

We can now run evals on each of the models and then compare the two to see the impact of the parameter we have changed:

```bash
jepa-playground eval runs/smooth_l1
jepa-playground eval runs/mse
jepa-playground results runs/smooth_l1 runs/mse
```

```text
prediction  kind    metric        n  mean     std  low  high
mse         knn     accuracy      1  0.332    -    -    -
mse         linear  accuracy      1  0.3496   -    -    -
...
smooth_l1   knn     accuracy      1  0.334    -    -    -
smooth_l1   linear  accuracy      1  0.3496   -    -    -
...
```

For what each column means, read [Compare runs](guides/evaluate.md#compare-runs).

Note: these values mean nothing, as the labels are random and the test images are the training images in this example. For a proper evaluation, train on a real dataset, as in [Train on CIFAR-10](#train-on-cifar-10) below. The probes are then fitted on its training split and scored on its test split.

```bash
jepa-playground view runs/    # opens the browser-based viewer tool
```

Open [Compare](guides/viewer.md#compare). "Config differences" lists the key you changed. RankMe, a [collapse diagnostic](metrics.md#collapse), ends at 4.48 for `smooth_l1` and 4.49 for `mse`. On random images that does not rank the two.

## Train on CIFAR-10

You will likely want to train on real datasets to get meaningful numbers.

To train on CIFAR-10, which the first command downloads to `data/`:

```bash
jepa-playground train ijepa/cifar10_IJEPA
jepa-playground train ijepa/cifar10_IJEPA run.name=ijepa_mse loss.prediction=mse
jepa-playground eval runs/ijepa_cifar10
jepa-playground eval runs/ijepa_mse
jepa-playground view runs/
```

To read about further part swaps that can be made out of the box, read [Compose a model from parts](guides/compose.md).
