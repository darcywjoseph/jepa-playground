# Commands

```text
usage: jepa-playground [-h] [--version] command ...

positional arguments:
  command     one of the commands below
  args        the subcommand's arguments; see <command> --help

options:
  -h, --help  show this help message and exit
  --version   show program's version number and exit

  config     list the shipped configs and sweep grids, or print one
  parts      list the parts a config can name, or those of one key
  collect    play episodes of an environment into a Lance dataset
  convert    turn an HDF5 episode file into a Lance dataset
  new        copy a small JEPA here, to write a method of your own from
  train      train the method the config's variant key names
  sweep      train every combination of a grid of settings and seeds
  import     turn published weights into a run, without training
  eval       evaluate a run: probes, planning, rollouts, latent analysis
  bench      time the model step, a log step and the data loader
  bench-env  time environment steps, with and without rendering
  results    print the table of result files, or compare two planning results
  view       open the web viewer on a directory of runs
```

## config

```text
usage: jepa-playground config [-h] [name]

Lists the shipped configs and sweep grids, or prints one.

positional arguments:
  name        a config name from the list, e.g. ijepa/cifar10_IJEPA

options:
  -h, --help  show this help message and exit
```

## parts

```text
usage: jepa-playground parts [-h] [name]

List the parts a config can name, under the key that picks them, with what each does.

Usage:
    jepa-playground parts
    jepa-playground parts views

A key is followed by the methods whose config has it. Datasets and augmentations are not here: an unknown name of one
is refused with the names there are.

positional arguments:
  name        a key or one word of it, e.g. loss.target, target or loss

options:
  -h, --help  show this help message and exit
```

## collect

```text
usage: jepa-playground collect [-h] [key=value ...]

Collects episodes of an environment, played by a policy, into a Lance episode dataset.

Usage:
    jepa-playground collect env=tworoom policy=expert episodes=1000 out=data/tworoom.lance
    jepa-playground collect env=tworoom policy=planner run=runs/lewm_tworoom episodes=100 out=data/planned.lance

positional arguments:
  key=value   a setting from the list below

options:
  -h, --help  show this help message and exit

settings:
  env           the environment: cube, pusht, reacher, scene, toy, tworoom
  policy        what chooses the actions: expert, planner, random
  episodes      how many episodes the dataset is to hold
  out           the Lance dataset to write, ending in .lance
  noise         spread of Gaussian noise on each action, as a share of the action range (default: 0.0)
  seed          seed of the first episode; the next one has the seed after it (default: 0)
  num_envs      episodes played side by side; it changes no data, except a planner's by rounding (default: 16)
  max_steps     ends an episode that has not reached its goal (default: the environment's)
  image_format  png keeps every pixel as it is, jpeg is smaller (default: png)

policy=planner needs run=, the run directory of a world model, and plans to the goal of each episode with it. It also
takes device= (auto, cuda, mps or cpu) and the planning settings of `jepa-playground eval <run> plan`, with the same
defaults: planner=, horizon=, receding_horizon=, action_prior=, batch_tokens= and those of the planner, such as
samples= for cem.

Run a stopped collection again to continue it, or with more episodes to add to it.
```

## convert

```text
usage: jepa-playground convert [-h] [--image-format {png,jpeg}] source destination

Turns an HDF5 episode file in the stable-worldmodel layout into a Lance episode dataset.

Usage: jepa-playground convert data/pusht_expert_train.h5 data/pusht_expert_train.lance

positional arguments:
  source                the HDF5 episode file
  destination           the Lance dataset to write, ending in .lance; run a stopped conversion
                        again to continue it

options:
  -h, --help            show this help message and exit
  --image-format {png,jpeg}
                        png keeps every pixel as it is, jpeg is smaller (default: png)
```

## new

```text
usage: jepa-playground new [-h] name

Copy the example method into the working directory, as the start of a method of your own.

positional arguments:
  name        the folder to make, which is also the method's import path, e.g. my_jepa

options:
  -h, --help  show this help message and exit
```

## train

```text
usage: jepa-playground train [-h] config [overrides ...]

Trains the method the config's variant key names.

positional arguments:
  config      a YAML config file, or the name of a shipped config, e.g. ijepa/cifar10_IJEPA
  overrides   config values to replace, as section.key=value, e.g. optimization.lr=3e-4

options:
  -h, --help  show this help message and exit
```

## sweep

```text
usage: jepa-playground sweep [-h] [--print] grid

Trains and evaluates every combination of a grid of settings and seeds, one run after another.

positional arguments:
  grid        a YAML grid file, or the name of a shipped one, e.g.
              ijepa/sweeps/cifar10_lr_prediction

options:
  -h, --help  show this help message and exit
  --print     print the train and eval commands of every run, one run per line, instead of running
              them, to share the runs between machines; a checkpoint the config takes settings
              from must be on this one

ijepa/sweeps/cifar10_lr_prediction is an example grid to run as it is or copy and edit:

  jepa-playground config ijepa/sweeps/cifar10_lr_prediction > grid.yaml

  # 2 learning rates x 2 prediction losses x 3 seeds = 12 runs.

  config: ijepa/cifar10_IJEPA

  settings:
    optimization.lr: [1.0e-3, 3.0e-4]
    loss.prediction: [smooth_l1, mse]
    optimization.epochs: [100] # the same in every run, so not in the run names

  seeds: [0, 1, 2]

  eval: # what to write after `jepa-playground eval <run>`
    - probe=knn,linear

config is a YAML config file or the name of a shipped config. settings, which may be left out, gives a list of values
for each config key. A run is named after the config's run.name, the settings that vary and the seed, such as
ijepa_cifar10_prediction=mse_lr=0.001_s0. eval, which may be left out too, lists the evaluations of every
run, each written as after `jepa-playground eval <run>`, such as plan episodes=50 or probe=knn checkpoint=all.

Run the command again to go on after an interruption: it skips the finished runs, resumes a half-trained one and
evaluates a trained one that lacks a result. A run or an evaluation that fails does not stop the ones after it, and the
command then exits with status 1.
```

## import

```text
usage: jepa-playground import [-h] config folder [overrides ...]

Turns weights that the authors of a method publish into a run that eval, results and view read as
a finished one.

positional arguments:
  config      a YAML config file, or the name of a shipped config, e.g. lewm/pusht_LeWM
  folder      the folder with the authors' weights.pt, e.g. downloads/lewm-pusht
  overrides   config values to replace, as section.key=value, e.g. run.name=lewm_published

options:
  -h, --help  show this help message and exit
```

## eval

```text
usage: jepa-playground eval [-h] [--device {auto,cuda,mps,cpu}] run_dir [task ...]

Evaluates a run and writes result-<kind>.json into its run directory.

Usage:
    jepa-playground eval <run_dir> [probe=knn,linear [k=20 epochs=100 ...]] [--device auto|cuda|mps|cpu]
    jepa-playground eval <run_dir> plan [planner=cem episodes=200 samples=300 env=pusht ...]
    jepa-playground eval <run_dir> rollout [horizon=5 ...]
    jepa-playground eval <run_dir> state_probe [ridge=1.0 env=pusht ...]
    jepa-playground eval <run_dir> analysis [episodes=200 frames=2000 env=pusht ...]
    jepa-playground eval <run_dir> agreement other=<run_dir> [episodes=200 ridge=1.0 ...]

The first runs kNN and linear probes on frozen features. The others need a world model: plan measures how often
planning reaches a goal taken from held-out episodes and how many starts are there already, rollout the error of
imagined latents by horizon, and state_probe how well a linear map reads the state from a latent. analysis writes state
probes and PCA of the latents for the viewer. agreement compares the latents of the run with those of the run in other=
on the same held-out frames. Any setting of the task or of its planner can be replaced. env= is needed only when the
run's config does not name its environment. A planner other than the default writes result-plan-<planner>.json.
plan searches for as many episodes at a time as batch_tokens= allows, and at least one. Lower it if memory runs out, and
then samples=.

checkpoint=<step> with any task but agreement evaluates the snapshot at that step, and checkpoint=all every snapshot of
the run, where logging.snapshot_every kept some. If a V-JEPA 2 run has the step in both phases, phase= says which; with
checkpoint=all it keeps to one. The result goes to snapshots/<step>/result-<kind>.json, or snapshots/<phase>-<step>/,
and its checkpoint_step is the step. The images for the viewer are only made without checkpoint=. A snapshot that
fails does not stop checkpoint=all: the others are still evaluated, and the command ends with an error that names it. A
result the chosen snapshots had before is moved to result-<kind>.json.old until the new one is written.

positional arguments:
  run_dir               a run directory, e.g. runs/ijepa_cifar10
  task                  probe=knn,linear (default), or plan, rollout, state_probe, analysis or
                        agreement, each followed by settings as key=value; checkpoint=<step> or
                        checkpoint=all evaluates snapshots, phase= those of one phase

options:
  -h, --help            show this help message and exit
  --device {auto,cuda,mps,cpu}
                        where the probes run (default auto)
```

## bench

```text
usage: jepa-playground bench [-h] [--warmup WARMUP] [--steps STEPS] [--data-batches DATA_BATCHES]
                             [--phase PHASE] [--out OUT]
                             config [overrides ...]

Time a config's training step, its logging and its data pipeline separately.

Usage:
    jepa-playground bench <config.yaml> [section.key=value ...] [--phase NAME] [--out file.json]

Model step:
    The method's own training loop runs on fake data, and making a batch is not timed. Every fourth step has a new
    batch, because the time and memory of a step depend on the masks drawn for it. The first step on a batch can be
    slower and is left out. The model step is timed on one of the other three, which neither logs nor runs the
    diagnostics. A long run draws more masks, so it can need more memory.

Log step:
    The extra time of a step that logs, compared with the plain step after it, on the same batch. A p10 below 0 means
    the noise is larger than the cost.

Diagnostics:
    The extra time of a step that also runs the diagnostics, compared with the step before it that logs, on the same
    batch. Fake inputs are repeated up to the number a run measures if its data holds out enough.

    The shares of training assume the config's logging.log_every and logging.diagnostics_every. They leave out
    waiting for data, checkpoints, the kNN check and the images of logging.media_every. What the diagnostics measure,
    and so their cost, is set by logging.diagnostics.

Data:
    The loader as configured, with no model. `--data-batches 0` skips it.

The bottleneck is whichever half delivers fewer samples per second.

positional arguments:
  config                a YAML config file, or the name of a shipped config, e.g.
                        ijepa/cifar10_IJEPA
  overrides             config values to replace, as section.key=value, e.g. runtime.device=cpu

options:
  -h, --help            show this help message and exit
  --warmup WARMUP       untimed steps before timing, rounded up to a multiple of 4 (default 12)
  --steps STEPS         timed steps, rounded up to a multiple of 4; each figure comes from a
                        quarter of them (default 32)
  --data-batches DATA_BATCHES
                        data batches to time; 0 skips the data half (default 20)
  --phase PHASE         the V-JEPA 2 phase to measure, e.g. pretrain or cooldown
  --out OUT             write the result JSON here
```

## bench-env

```text
usage: jepa-playground bench-env [-h] [--copies COPIES [COPIES ...]] [--seconds SECONDS]
                                 [--out OUT]
                                 name

Time how fast an environment steps, with and without rendering.

Usage: jepa-playground bench-env <name> [--copies 1 16 256] [--seconds 2] [--out file.json]

positional arguments:
  name                  the environment: cube, pusht, reacher, scene, toy, tworoom

options:
  -h, --help            show this help message and exit
  --copies COPIES [COPIES ...]
                        copies to step together (default 1 16 256)
  --seconds SECONDS     stepping time per measurement (default 2)
  --out OUT             write the result JSON here
```

## results

```text
usage: jepa-playground results [-h] [--paired a b] [paths ...]

A table of result files, averaged over the runs that differ only by seed, with a column per setting that differs.

Usage:
    jepa-playground results runs/
    jepa-playground results runs/*/snapshots
    jepa-playground results --paired runs/a/result-plan.json runs/b/result-plan.json

The second reads the results of snapshots, which eval writes with checkpoint=, and has a row per training step: the mean
over the seeds measured at that step, with n saying how many. The result of a finished run given with them is in a row
of its own, marked (final).

The third compares two planning results from the same starts, episode by episode, in place of the table.

positional arguments:
  paths         run directories, the directory that holds them, or result files, e.g. runs/; for
                the results at each step, the snapshots folders of runs, e.g. runs/*/snapshots

options:
  -h, --help    show this help message and exit
  --paired a b  two result files of plan with the same starts, to compare episode by episode
```

## view

```text
usage: jepa-playground view [-h] [--host HOST] [--port PORT] [--no-browser] runs

A local web viewer for a directory of runs.

positional arguments:
  runs          the directory holding the run directories, or one of them, e.g. runs/

options:
  -h, --help    show this help message and exit
  --host HOST   address to listen on (default 127.0.0.1, this machine only)
  --port PORT   port to listen on (default 8642)
  --no-browser  do not open the page in a browser
```
