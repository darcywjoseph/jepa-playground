# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Breaking

- LeWM holds out the same episodes for every `run.seed`. The new `data.split_seed` picks them, and a LeWM config of your
  own needs it.
- LeWM holds out other episodes than 0.2.0 did, whatever its `data.split_seed`. Train a run again before you evaluate or
  resume it. Adding `split_seed` to its saved `config.yaml` is not enough, because episodes it trained on would count as
  held out. Adding episodes to a dataset or deleting some no longer moves the others between training and held-out,
  because the side of an episode no longer depends on the others. For the same reason `data.test_fraction` is now about
  the share held out, and not exactly.
- The first layer of LeWM's action encoder has 10 units, as in the authors' code, where it was as wide as a step's
  action, `model.action_dimension` times `data.frameskip`. The new `model.predictor_smoothed_dimension` sets the width,
  and a LeWM config of your own needs it. So does the `config.yaml` of a run saved before this, in its `model` section,
  or `eval` and a resume stop with an error: give it the width the run was trained with, 10 on PushT, TwoRoom and
  Reacher and 25 on Cube and Scene. To resume a Cube or Scene run, also give `train`
  `model.predictor_smoothed_dimension=25`. `import` takes the published Cube weights.
- The table of `results` has the ends of the 95% interval in columns `low` and `high`, in place of its half-width in
  `±95%`. The rows of `results.aggregate` and of the viewer's `/api/results` have `low`, `high` and `episodes` in place
  of `half_width`. `/api/results` returns the runs named with `run=`, and its rows have no `model`.
- A planner of your own in `PLANNERS` receives a list of `torch.Generator`, one per episode, where `eval <run> plan`
  passed a single one before. Draw the random numbers of each episode with its own generator.
- `eval <run> plan` on PushT starts exactly at the recorded state. The agent used to start up to 5 of the table's 512
  pixels further on, and the T up to 4, so scores on PushT can move. The evaluation of the LeWM authors, in
  stable-worldmodel, still takes the physics step that moves them, so a PushT episode no longer starts exactly as
  theirs does. `collect env=pusht` gives a slightly different episode for about 1 seed in 8, most of them seeds that
  start the agent on the T.
- `planner=cem` and `planner=icem` divide by `topk - 1`, and no longer by `topk`, when they refit the spread of the plans
  they sample. The scores of `eval <run> plan` with either planner change. With `topk=1` the spread is not defined, so
  rounds after the first no longer improve the plan: use `topk=2` or more.
- No TwoRoom episode starts at its goal. About 2 in 100 seeds did, such as 49, 79 and 84, and `collect env=tworoom` wrote
  most of them as a success of one step. They have another goal now, so a dataset collected again differs in those
  episodes and in no others. The scores of `eval <run> plan` do not change.
- The result file of `linear` has the learning rate and weight decay the probe chose under `meta`, and no longer under
  `metrics`. `results`, `results.aggregate` and the viewer no longer average them over seeds as if they were scores, and
  `eval` no longer prints them. A result written before this keeps both rows until you evaluate the run again.
- The state probe of `eval <run> state_probe` and `eval <run> analysis` fits an angle as its sine and cosine and scores
  the two as one R², because the number itself jumps at a whole turn and no linear map can follow it. `r2`,
  `r2_<name>` of an angle, `rollout_r2_h<h>` and `rollout_r2_drop_h<h>` move on PushT and Reacher. On one PushT run
  `r2_block_angle` goes from 0.74 to 0.90 and `r2` from 0.70 to 0.72. Evaluate a run again before you compare it with a
  new one. The viewer shows the true and the predicted angle within one turn, from 0 to 2π.
- An environment of your own in `jepa_playground.envs.ENVS` no longer takes `at_goal`. Give its class a method
  `_at_goal` that returns whether it is at its goal.
- The observation of PushT is its state, 7 numbers, and the info holds `state` and `proprio`. The observation was a
  dictionary of the two, and the info was empty. An environment of your own gives its state column, and `proprio` if it
  has one, in the info too, because `collect` and `eval <run> plan` no longer look for them in the observation.
- `analysis.json` no longer has `column`, the name of the state column.
- `python -m` on the module of a command or a method, such as `python -m jepa_playground.eval runs/x`, now does nothing
  and prints no error. Use the `jepa-playground` command, such as `jepa-playground eval runs/x`. `training.main` takes no
  description, so a train module of your own that ends in `training.main(__doc__)` stops with an error under `python -m`.
  Train it with `jepa-playground train <config>`.
- `bench` times the training step once, in the method's own training loop, on a new batch every fourth step, so the time
  and the memory of a method that draws masks cover several draws, as in a run. It also timed a copy of the step, and
  the two disagreed. `model_step_ms_median`, `model_samples_per_second` and `bottleneck` come from the loop now,
  `peak_memory_mb` covers the diagnostics too, and `loop_step_ms_median` is gone from the result file. `warmup` and
  `steps` under `meta` are the steps it ran. Run `bench` again before you compare with an older result.
- `bench` stops with an error for a method of your own whose `train` does not loop over `training.steps`. It used to
  report the step without the cost of logging.
- `results` and the viewer average seeds only if they were evaluated at the same epoch and training step, where one of
  the two was enough before. In a table or curve of snapshots, the same step is enough. Seeds of a method of your own
  that holds out other data for each `run.seed` can end at different epochs or steps and then get a row each, as can
  LeWM seeds trained with 0.2.0. Hold out the same data for every seed, as LeWM does with `data.split_seed`.

### Added

- The result file of `plan` lists the episodes it planned, each with its start and whether it succeeded.
- The `success_rate` and `success_rate_unsolved` of a single planning run have a 95% Wilson interval, which covers the
  episodes drawn and not another training seed or another draw of the planner's noise. `results` shows both, and
  `eval <run> plan` and the viewer show that of `success_rate`.
- Each environment in `jepa_playground.envs.ENVS` names the entries of its state that are factors of variation, in
  `factors`, and those of them that are angles, in `angles`. The environment pages list them.
- `jepa-playground results --paired <a> <b>` compares two planning results episode by episode. It prints the difference
  of their success rates with a 95% interval, how many episodes each solved alone and the exact McNemar p value.
- `eval <run> analysis` reports how close the latents of held-out frames are to a standard normal, as
  `gaussian_distance`, and how evenly their variance is spread, as `isotropy`.
- `import` turns the weights the LeWM authors publish into a run that `eval`, `results` and `view` read, without
  training. A method of your own can have it too, through the new `import_weights` of `Method`.
- `eval <run> analysis` reports how well single latent dimensions follow the environment's factors of variation, as
  `matched_pearson`. `analysis.json` lists the dimension matched to each factor under `matched`.
- `eval <run> analysis` reports whether frames that are close in the latents are close in the environment's factors of
  variation, as `trustworthiness`, and the other way round, as `continuity`.
- `eval <run> agreement other=<run>` compares the latents of two runs on the same held-out frames, and reports whether
  they agree up to the order and sign of their dimensions, a rotation or a linear map.

### Changed

- `eval <run> plan` gives another score for the same `seed` than 0.2.0 did, because it draws other starts and other
  random numbers for the planner. Plan with a run again before you compare it with a new one. A result written before
  this change records the same settings as a new one, so a sweep skips a run that has one, and `results` averages old
  and new results together.
- An episode of `plan` no longer depends on the others planned with it. The first 50 episodes of `episodes=200` are
  those of `episodes=50`, with the same starts and the same random numbers.
- The GPU memory of `eval <run> plan` no longer grows with `episodes`, nor that of `collect policy=planner` with
  `num_envs`, because they search for a group of episodes at a time. The new setting `batch_tokens` sizes the group.
  Lower it if memory runs out.
- `eval <run> plan` plans 200 episodes by default, up from 50, and takes about four times as long. `episodes=50` gives
  the old count, and a run whose held-out episodes have fewer than 200 starting points needs a lower `episodes=`.
- `eval <run>` without a task on a LeWM or V-JEPA 2-AC run names the tasks that work for a world model, such as `plan`
  and `rollout`, when it refuses to probe the run.
- The table of `results` shows a string setting without quotes, also if it reads as a number, `null` or `true`.

### Fixed

- The main memory of `eval <run> plan` no longer grows with `goal_offset_steps`. It held every frame between each start
  and its goal and used only those two, which took 1.35 GiB more for 200 episodes of PushT.
- `lewm/tworoom_LeWM` trains on windows of 4 frames, as the authors' code and published weights do. It had windows of
  2, the paper's value for TwoRoom, so the predictor of a model trained with it before sees one frame and not three.
- The kNN probe of `eval` gives the right accuracy at a low `temperature=`. At about 0.011 and below it could report one
  far too low, without a warning. Results at the default of 0.07 are unchanged.
- PushT no longer counts a T at a wrong angle as a success when the goal's angle is negative, as it is for half of the
  goals that `envs.make("pusht", ...)` draws.
- The arguments of an encoder, projector, prediction loss or target normalisation you register are settings in the
  config, as those of a regulariser or predictor are. An argument `width` of an encoder is `model.encoder_width`, `bias`
  of a projector is `model.projector_bias`, and `delta` of a loss or normalisation `huber` is `loss.huber_delta`. An
  argument the shipped encoder also has is no such setting. The sizes still come from `model.depth` and the like, and
  any other, such as `drop_path`, keeps your default unless the method sets it. A run trained before with a setting such
  as `loss.huber_delta` in its file trained with the part's default, so write the default in the run's `config.yaml`,
  and in the file you resume with, before you resume or evaluate it.
- A predictor you register takes every argument its constructor has as a setting, and a run saves those left at their
  defaults. One with the name of a setting that only other methods have, such as `dropout` for I-JEPA, was refused as an
  unknown key.
- The "Results" table on the viewer's Compare screen leaves out the runs you untick, as the curves do. It averaged an
  unticked seed with the others and kept the row of an unticked experiment.
- The "Results" table on Compare says so when the results of the runs you tick cannot be loaded. It used to keep the
  rows of the runs ticked before.
- The clouds on the viewer's Latent analysis screen turn at one steady speed. Each change of the axes or of the models
  compared used to make them turn faster and slow the page down, until it was reloaded.
- `results` and the viewer average a seed trained with `logging.media_every` set with the seeds trained without it.
  Logging images does not change what a run learns.
- `results` and the viewer average seeds trained with another `data.num_workers` or `eval.knn_every`. Neither changes what
  a run learns, except that 0 workers is another random draw than 1 or more. A resume may change `eval.knn_every` too,
  and no longer warns that another number of workers changes how the run ends.
- `results` averages benchmarks that differ only in `logging.media_every` or `logging.snapshot_every`. `bench` uses
  neither.
- Building the Kinetics-400 cache on Linux no longer hangs at about 1,000 videos, or fails in a container with a small
  `/dev/shm`.
- `collect policy=planner` no longer plans for episodes that have already ended, so it finishes sooner.
- `bench --phase pretrain` reports what a log step and the diagnostics cost with `pretrain_checkpoint` set too.
- `bench` with too few batches to time the data loader, as with the shipped batch size and `data.fake_data=true`, says so,
  reports the rest and exits 0. It used to time the model and then print only an error. A missing dataset now stops it
  before the model is timed.
- The viewer keeps loading when you leave a run's page and come back before it has loaded. Each time that happened left
  a connection open, and after about six of them nothing loaded until you closed the tab.
- `bench` reports the rate the data loader sustains at any `data.num_workers`. Above 4 workers it was mostly too high,
  about 1.6 times at 12, so `bottleneck` could say `model` when the data was slower. It now needs at least 3 batches
  per worker.
- `data.fake_data=true` gives LeWM more training windows than the shipped batch of 128 at any window length. It gave 125
  at the shipped settings, so `train` refused to start. It gave none when a window spanned more than 40 steps,
  as 9 frames do at the shipped frameskip of 5, and `bench` failed there too.
- The error for frames of another size than the model takes, such as LeWM on 64-pixel episodes you collected, names
  `model.image_size`.
- `train` and `eval` on a Mac no longer wait up to 5 seconds for each data loader worker when the loader closes. With the
  shipped 4 workers, a run of I-JEPA on CIFAR-10 ended 20 seconds late and its `eval` took 40 seconds longer.
- `train` on V-JEPA or V-JEPA 2 with `data.fake_data=true` works at the shipped batch size of 32. The fake videos left
  17 to train on, so it refused to start. They now leave 33.

## [0.2.0]

### Breaking

- PyTorch 2.14 and torchvision 0.29 are the oldest versions supported, up from 2.12 and 0.27. Earlier PyTorch computes
  layer norm wrongly on Apple silicon.
- Configs written for 0.1.0 are refused, because settings were renamed and added. Print the shipped config again with
  `jepa-playground config <name>` and carry your changes over with the table below.
- Runs trained with 0.1.0 cannot be resumed or evaluated with this version. Keep 0.1.0 installed for those. The viewer
  and `results` still read them.

| Method | 0.1.0 | Now |
| --- | --- | --- |
| I-JEPA, V-JEPA, V-JEPA 2 | `mask` section | `views` section, with a `views.type` |
| V-JEPA, V-JEPA 2 | `mask.num_blocks`, `mask.aspect_ratio` | `views.num_target_blocks`, `views.target_aspect_ratio` |
| I-JEPA, V-JEPA, V-JEPA 2 | `loss.target: none` | `loss.target: backprop` |
| I-JEPA, V-JEPA, V-JEPA 2, V-JEPA 2-AC | `model.num_heads` for encoder and predictor | `model.predictor_num_heads` for the predictor |
| V-JEPA 2-AC | `data.num_frames`, `loss.auto_steps` | `views.num_frames`, `loss.rollout_steps` |
| LeJEPA | `data.num_views` | `views.num_views` |
| LeJEPA | `model.class_token: true` or `false` | `model.pool: class_token` or `mean` |
| LeJEPA | `model.head_dimension` | `model.linear_head_dimension` |
| LeJEPA | `model.projector_hidden: 2048` | `model.projector_hidden: [2048, 2048]` |
| LeWM | `model.history_size: 3` | `views.num_frames: 4`, one more than the history |
| LeWM | `model.projector_hidden: 2048` | `model.projector_hidden: [2048]`, and `model.predictor_output_hidden: 2048` |
| LeWM | `model.predictor_heads` | `model.predictor_num_heads` |
| LeJEPA, LeWM | `loss.sigreg_projections` | `loss.sigreg_num_slices` |

- `metrics.jsonl` has `feature_std`, `feature_std_min` and `rankme` in place of `emb_std`, `emb_std_min` and `emb_rank`.
  They are measured on fixed held-out inputs instead of the training batch, in records of their own every
  `logging.diagnostics_every` steps, so the values do not compare with 0.1.0's.
- A method of your own that trains with `training.train_masked` needs a loader of `views.Batch` instead of tuples, and a
  model with `representations`, `trained_parts` and `comparison`, which a subclass of `jepa.JEPA` has. `log_media` gets
  the targets as one more argument, and `training.log_step` no longer takes `emb`. A method with a loader and a loop
  of its own needs no change otherwise.
- `predictor.Predictor` is now `predictor.TransformerPredictor`. The `jepa_playground.masking` package is replaced by
  `jepa_playground.views`, and the `model` modules of I-JEPA and V-JEPA by `jepa_playground.jepa`.
- The PushT and TwoRoom environments have no constructor arguments, variation space or human render mode, and
  `TwoRoomEnv` is now `TwoRoom`. A TwoRoom observation is the agent's position, `[2]`, without the goal and the doors.
  PushT's reward is always 0, as TwoRoom's was. A seed draws other starts and goals than in 0.1.0. The columns of
  collected episodes are the same.

### Added

- `jepa-playground sweep` trains and evaluates every combination of a grid of settings and seeds. Run it again after an
  interruption to go on. `--print` lists the commands, to share them between machines.
- `jepa-playground new <name>` copies a small working JEPA to start a method of your own from.
- `jepa-playground parts` lists the choices for each part and the methods that take them.
- Snapshots: `logging.snapshot_every` keeps the weights every so many epochs. `eval <run> checkpoint=<step>` or
  `checkpoint=all` evaluates them, and `results runs/*/snapshots` and the viewer show the results by step.
- `views.type` picks how a batch is masked, augmented or cut into windows. It also takes a class of your own, as
  `module.Class`.
- `model.projector`, `loss.target_normalization`, `loss.regularizer_input` and `loss.sigreg_num_slices` for I-JEPA,
  V-JEPA and V-JEPA 2.
- `loss.prediction`, `loss.target`, `loss.target_normalization`, `model.pool` and `model.projector` for LeJEPA and LeWM,
  and `loss.regularizer_input` for LeWM. `model.predictor=none` trains LeWM without a predictor.
- The arguments of a regulariser or predictor you register are settings in the config.
- Training logs collapse diagnostics for every method, of the predictions and the encoder being trained too, with the
  gradient norm of each part, the norm of the targets and the loss of always predicting the mean target.
  `logging.diagnostics=full` adds norms by block and by loss term, and images of the spectra.
- LeWM and V-JEPA 2-AC log their loss with the true and with shuffled actions, and the error of rollouts of 1, 3 and 5
  steps.
- `bench` reports what a log step and the diagnostics cost.
- A [documentation site](https://darcywjoseph.github.io/jepa-playground/).

### Changed

- The PushT and TwoRoom environments are rewritten for this package. PushT follows Diffusion Policy and DINO-WM.
- `results` has a column for each setting that differs between runs. Lines under the table name what else differs and
  the runs without results.
- `loss.regularizer_weight` is 0.005 in the I-JEPA config, down from 0.05. It has no effect until a regulariser is on.
- `prediction_loss` is logged without a regulariser too, except by V-JEPA 2-AC.
- More settings that cannot work are refused before the run directory is made, such as a `model.image_size` that is not
  a multiple of `model.patch_size`.

### Fixed

- `loss.prediction=smooth_l1` no longer fails on Apple silicon in V-JEPA 2-AC.
- `results` and the viewer average seeds that ran for the same epochs but, holding out different episodes, in different
  numbers of steps. Runs on your own images or Kinetics-400 from different `data.data_dir` folders are no longer
  averaged.
- A new run in the directory of one that never saved a checkpoint deletes the results and features left there.

## [0.1.0]

### Added

- Methods: I-JEPA, V-JEPA, V-JEPA 2, V-JEPA 2-AC, LeJEPA and LeWM, each with a shipped config.
- Encoder, predictor, prediction loss, target and regulariser chosen by name in the config.
- Config overrides as `section.key=value`, and refusal of settings that cannot work.
- A run directory per run, with exact resume after an interruption.
- Probes on frozen features: kNN, linear and online linear, with a results table over seeds.
- World models: planners (CEM, iCEM, MPPI, gradient descent, random), the PushT, TwoRoom and toy environments,
  episode datasets in memory or HDF5, and planning, rollout, state probe and latent analysis evaluations.
- A local web viewer for runs, comparisons and latent analysis.
- A benchmark of the model step and the data loader.
- The `jepa-playground` command: `config`, `train`, `eval`, `bench`, `results` and `view`.

### Fixed

- A config file that leaves out a key of its variant's shipped config is refused when it is read. It used to fail
  when training first needed the key, which could be after an epoch.
- I-JEPA and V-JEPA masks cut to the smallest in the batch keep a random subset of their tokens. They used to keep
  the first ones, so the context came mostly from the top rows and the first frames. Runs train on different masks
  than before.
- A new run is refused in a directory that holds a checkpoint but no `config.yaml`, where it used to continue from that
  checkpoint.

[Unreleased]: https://github.com/darcywjoseph/jepa-playground/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/darcywjoseph/jepa-playground/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/darcywjoseph/jepa-playground/releases/tag/v0.1.0
