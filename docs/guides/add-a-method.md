# Add a method

A method is the training code that a config's `variant` key names. It fixes what is predicted from what, which swapping parts cannot change. If the JEPA you want differs from the out-of-the-box methods in this way, you can write a method of your own. This page walks through starting one, changing its loss and training it, then lists the functions a method registers.

## Start a method

Start from a small worked JEPA via:

```bash
jepa-playground new my_jepa
```

This writes a small image JEPA, which trains as it is, to the folder `my_jepa/`. You will need to run every later command from the directory that holds that folder.

The folder holds three files:

| File | Holds |
| --- | --- |
| `train.py` | the model, `build`, `training_step`, `train`, `check` and the call that registers them |
| `config.yaml` | the settings, with `variant: my_jepa.train`, the import path of `train.py` |
| `__init__.py` | a docstring |

## Change the loss

As an example, we will add a cosine distance to the loss of the new method.

`Model.compare` in `my_jepa/train.py` scores a prediction against its target. First, import `torch.nn.functional` in that file:

```python
from torch.nn import functional as F
```

Then replace the method:

```python
    def compare(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Returns the loss of a prediction, a scalar."""

        distance = 1 - F.cosine_similarity(prediction, target, dim=-1).mean()
        return self.prediction_loss(prediction, target) + distance
```

To change other parts of the loss:

- `Model.predict` calls the predictor.
- `Model.forward` holds the rest of the loss.

Note: the diagnostics also call `predict` and `compare`, so a change to how a prediction is made or scored belongs in those two methods.

## Train and evaluate

The config that `new` writes trains on random images, so we can train and evaluate the method straight away:

```bash
jepa-playground train my_jepa/config.yaml
jepa-playground eval runs/my_jepa_fake
```

This will print the below:

```text
epoch 0 step 0 loss 6.7953 lr 1.00e-04 wd 0.040 prediction_loss 1.4192 regularizer_loss 107.5224
...
epoch 3 step 15 loss 1.1923 lr 1.62e-04 wd 0.347 prediction_loss 0.3242 regularizer_loss 17.3636
...
saved runs/my_jepa_fake/ckpt.pt
knn: accuracy 0.3379, wrote runs/my_jepa_fake/result-knn.json
linear: accuracy 0.3555, val_accuracy 0.03922, lr 0.03, weight_decay 0, wrote runs/my_jepa_fake/result-linear.json
```

Note: these accuracies mean nothing, as the random training and test images are the same.

To train on CIFAR-10 instead:

```bash
jepa-playground train my_jepa/config.yaml data.fake_data=false data.num_workers=4 \
  optimization.epochs=100 run.name=my_jepa_cifar10
```

## Registered functions

The last line of `train.py` registers the functions that `jepa-playground` calls in a method. The four below are the ones you write:

- `training_step(model, batch, step)` computes the loss for one batch. It is required.
- `build(config, device, phase)` makes the model, the optimiser and the training loader. It is required.
- `check(config)` refuses settings that cannot work. It is optional.
- `train(config)` runs the training. The `train` command needs it.

The rest of this section gives the details of each.

`training_step(model, batch, step)` gets a batch of your loader, on the device, and the optimiser step. Here the batch is a `views.Batch` with `inputs`, `labels` and `masks`. It returns a dict of scalar tensors. `"loss"` is backpropagated, and the others are logged under their names.

`build(config, device, phase)` returns the model, the optimiser, the training loader and the number of classes. A part of your own that you build here needs no registry. To choose it by name in the config, add it to its [registry](add-a-part.md) in `train.py`, as in `components.REGULARIZERS["hinge_std"] = hinge_std`. If you add a module to the model, add it to what `trained_parts` returns, or it is not trained.

`check(config)` raises `ValueError` for a setting that cannot work.

`train(config)` runs the training. It calls `training.train_masked`, the loop of I-JEPA, V-JEPA and V-JEPA 2. A method that does not predict masked tokens writes its own loop, as `jepa_playground/variants/lejepa/train.py` does.

You can also add settings of your own. Any key you add to `config.yaml` can be read from `config`.

## Shared code

A method of your own does not need to write everything itself. The following code is shared by the out-of-the-box methods and can be used by yours:

- `training.start` makes the [run directory](runs.md), or continues it with `run.resume=true`.
- `training.train_masked` saves checkpoints and snapshots, and logs the [diagnostics](../metrics.md). It runs the online probe and the kNN check if the `eval` section turns them on.
- `eval` runs the [kNN and linear probes](evaluate.md) on `model.encode(inputs)`, `[B, N, D]`, averaged over the tokens.

Note: a model that does not subclass `JEPA` needs `encode`, `representations`, `trained_parts` and `comparison`, as `jepa_playground/variants/lejepa/model.py` has. The world model tasks of `eval` also need `load_world_model` and `held_out_episodes`, as `jepa_playground/variants/lewm/train.py` registers.
