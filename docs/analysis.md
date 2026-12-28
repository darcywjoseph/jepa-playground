# Analysis tools

This page lists the tools for analysing a model during and after training, then shows an example of each kind of image a run logs.

## Tools

The tools are:

| Tool | What it shows | Produced by | Where you read it |
| --- | --- | --- | --- |
| Diagnostics | spread and rank of the features, gradient and target norms | `train`, every `logging.diagnostics_every` steps | terminal, page of the run |
| Action diagnostics | whether a world model uses the actions, how fast its rollouts drift | the same | the same |
| Online probe | accuracy of a linear classifier trained beside the model | `eval.online_probe=true` | the same |
| kNN check | kNN accuracy during training | `eval.knn_every=1` | the same |
| [Training images](#images) | masks, prediction error, patch features, spectrum | `logging.media_every=500` | page of the run |
| [Held-out spectra](#spectrum) | the singular values behind RankMe | `logging.diagnostics=full` | page of the run |
| kNN and linear probes | class information in the frozen features | `eval <run>` | terminal, result files, viewer |
| [Probe images](#images) | neighbours, projection, t-SNE and spectrum of the test features | `eval <run>` | page of the run |
| Planning | share of goals reached, and every episode's frames | `eval <run> plan` | terminal, result file, Rollouts |
| Rollout error | latent error by number of steps predicted | `eval <run> rollout` | terminal, result file, Compare |
| State probe | how well a linear map reads the state from a latent | `eval <run> state_probe` | terminal, result file, viewer |
| Latent analysis | state probe, dynamics and principal components of the latents, whether each factor of variation has a dimension of its own, how close the latents are to a standard normal, and whether frames that are close in the latents are close in the state and the other way round | `eval <run> analysis` | terminal, `analysis.json`, Latent analysis |
| Agreement of two runs | whether the latents of two runs are the same up to reordering, rotation or a linear map | `eval <run> agreement other=<run>` | terminal, result file |
| Snapshots | an evaluation at each saved step | `eval <run> checkpoint=all` | terminal, page of the run, Compare |
| Results table | mean and 95% interval over seeds, or over the episodes of one planning run | `results runs/` | terminal |
| [Viewer](guides/viewer.md) | Runs, Compare, Rollouts and Latent analysis screens | `view runs/` | browser |

For what each metric means, read [Reading the metrics](metrics.md). For the methods each task can evaluate, read [Evaluate and compare runs](guides/evaluate.md).

## Images

Runs log images during training and evaluation. The page of a run shows the last image of each kind under "Latest media". Earlier ones stay in `media/<kind>/<step>.png` in the run directory.

The kinds of image, and the methods that log each, are:

| Kind | Logged by | With |
| --- | --- | --- |
| `masks` | I-JEPA, V-JEPA, V-JEPA 2 | `logging.media_every` |
| `prediction_error` | the same and V-JEPA 2-AC | `logging.media_every` |
| `patch_features`, `spectrum` | all but V-JEPA 2-AC | `logging.media_every` |
| `held_out_spectrum` | all | `logging.diagnostics=full` |
| `neighbours`, `projection`, `tsne`, `test_spectrum` | I-JEPA, LeJEPA, V-JEPA, V-JEPA 2 | `eval <run>` |

A method made with [`new`](guides/add-a-method.md) logs the last two rows. To log a picture of your own, call `run.log_image(path, kind, step, image)`.

The examples are from I-JEPA on CIFAR-10. The first four sections show a run of 6 epochs with SIGReg at `loss.regularizer_weight=0.05`, the last two a run of 300 epochs without a regulariser.

### Masks

<img src="assets/media-masks.png" width="552" alt="Eight images with their target patches tinted blue">

Blue patches are the targets. The context encoder sees the patches in full colour. The dark ones are neither.

### Prediction error

<img src="assets/media-prediction-error.png" width="552" alt="The same images in grey with target patches in shades of orange">

The brighter a target patch, the larger its error. The largest error in the image sets the scale, so compare patches within an image, but not across steps. V-JEPA 2-AC draws the true next frames above their errors.

### Patch features

<img src="assets/media-patch-features.png" alt="Eight test images above maps of their patch features">

Red, green and blue are the first three principal components of the patch features of all eight images. Here the sky and the ground behind the plane differ. At step 0 the colours followed only the position of the patch. I-JEPA and LeJEPA draw the same test images at every step. The others draw frames of the training batch.

### Spectrum

<img src="assets/media-spectrum-collapsed.png" width="48%" alt="Spectrum without a regulariser, its left chart mostly empty"> <img src="assets/media-spectrum.png" width="48%" alt="Spectrum with SIGReg, its left chart filled to the right edge">

The left chart of each image has the singular values, on a log scale of four decades. The right one has the standard deviation of each dimension. Both are sorted and scaled to their largest. Without a regulariser (first image) the singular values run out a quarter of the way across. With SIGReg they reach the edge. RankMe on held-out images was 2.4 and 18.4. A full spectrum shows that the features vary, [not that they are useful](metrics.md#collapse).

Note: `spectrum` uses the training batch. In LeWM the projector's batch norm can hide a collapse there, so read `held_out_spectrum` instead.

### Neighbours

<img src="assets/media-neighbours.png" alt="Four test images, each followed by its five nearest training images">

Each test image, in a light frame, is followed by its five nearest training images. A blue frame has the same class, an orange one does not. All five neighbours of the horse are horses.

### Projection and t-SNE

<img src="assets/media-projection.png" width="48%" alt="Test features on two principal components, coloured by class"> <img src="assets/media-tsne.png" width="48%" alt="t-SNE of the same features, coloured by class">

`projection` draws the test features on two principal components, one colour per class. Here animals are mostly on the left and vehicles on the right. Collapsed features make a line or a dot. `tsne` shows which classes sit apart. Distances between its groups mean nothing, and it does not show collapse. It needs the `tsne` extra: `pip install 'jepa-playground[tsne]'`.
