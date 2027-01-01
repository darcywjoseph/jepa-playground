# Data

This page covers where each method reads its data from and how to prepare each kind of dataset.

Image and video methods read `data.dataset` from `data.data_dir`. LeWM reads the episodes at `data.path`. V-JEPA 2-AC plays its own episodes as it trains and reads no dataset.

## Images

`data.dataset=cifar10`, `cifar100` and `imagenette` download to `data.data_dir` on first use.

To train on your own images, make one folder per class:

```text
data/my_images/
  train/<class>/
  test/<class>/
```

Then set `data.dataset=folder` and name the folder in `data.data_dir`:

```bash
jepa-playground train ijepa/cifar10_IJEPA run.name=my_images data.dataset=folder data.data_dir=data/my_images
```

`val/` is read if there is no `test/`. Every class in it must also be in `train/`. Images are resized and centre-cropped to `model.image_size`.

## Kinetics-400

To use Kinetics-400, download the labels and any number of the training parts:

```bash
mkdir -p data/kinetics400/targz
curl -o data/kinetics400/train.csv https://s3.amazonaws.com/kinetics/400/annotations/train.csv
curl -o data/kinetics400/targz/part_0.tar.gz https://s3.amazonaws.com/kinetics/400/train/part_0.tar.gz
```

The first run extracts the parts to `videos/` and decodes every video into one cache file.

Note: after you add a part, the next run decodes them all again.

## Published episodes

The shipped LeWM configs train on published episodes, which are hosted on Hugging Face:

| Config | Hugging Face dataset | File |
| --- | --- | --- |
| `lewm/pusht_LeWM` | `galilai-group/lewm-pusht` | `pusht_expert_train.lance` |
| `lewm/scene_LeWM` | `galilai-group/ogb_scene_single` | `ogb_scene_single.lance` |
| `lewm/tworoom_LeWM` | `quentinll/lewm-tworooms` | `tworoom.tar.zst` |
| `lewm/cube_LeWM` | `quentinll/lewm-cube` | `cube_single_expert.tar.zst` |
| `lewm/reacher_LeWM` | `quentinll/lewm-reacher` | `reacher.tar.zst` |

Lance files need the `data` extra, `pip install 'jepa-playground[data]'`. `hf` comes with the `huggingface_hub` package. A `.lance` dataset is ready to train on once downloaded:

```bash
hf download galilai-group/lewm-pusht --repo-type dataset --local-dir data
```

An archive holds one stable-worldmodel HDF5 file. The Cube and Reacher files are about 100 GB each. Convert the file to the `data.path` of the config. For example, for TwoRoom:

```bash
hf download quentinll/lewm-tworooms --repo-type dataset --local-dir data
tar -xf data/tworoom.tar.zst -C data
jepa-playground convert data/tworoom.h5 data/tworoom.lance
```

`convert` keeps every numeric column. Run a stopped conversion again to continue it.

## Collect episodes

To collect episodes of your own from an environment:

```bash
jepa-playground collect env=tworoom policy=expert episodes=20 out=data/my_tworoom.lance
```

This will print the below:

```text
collecting episodes 1 to 20 of tworoom, policy expert
20 of 20 episodes, 11.7 per second, 0:00:00 left, 100% reached the goal
saved data/my_tworoom.lance
```

The `policy=` setting picks how the agent acts:

| Policy | Acts by |
| --- | --- |
| `expert` | a script that knows the state and the goal. `reacher` has none |
| `random` | drawing evenly from the action space |
| `planner` | planning with the world model of `run=` |

`noise=0.1` adds Gaussian noise of a tenth of the action range to any policy. Run the command again with a larger `episodes=` to add to the dataset.

The shipped LeWM configs are for frames of 224 x 224 pixels. To train on frames of another size, set `model.image_size` to it and `model.patch_size` to a divisor of it, such as 64 and 8 for Toy.

Note: keep the environment's name in the file name, so that `eval` can find the environment.

## Lance episode format

Episodes are stored as Lance datasets. A dataset has one row per step. The rows of an episode are next to each other and share its `episode_idx`. The columns are:

| Column | Type | Holds |
| --- | --- | --- |
| `episode_idx`, `step_idx` | int32 | the episode, and the step in it |
| `pixels` | binary | the frame before the action, as PNG or JPEG |
| `action` | fixed-size list of floats | the action taken, NaN in an episode's last row |
| `state`, `observation` or `proprio` | fixed-size list of floats | the state, under the environment's name for it, such as [`state` in PushT](../environments/pusht.md) |
| `seed` | int64 | the seed that resets the environment to the same layout |

Training needs `episode_idx`, `pixels` and `action`. `plan`, `state_probe` and `analysis` also need the state column. Other columns are allowed.
