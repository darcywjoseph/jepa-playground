# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0]

### Breaking

- LeWM holds out the same episodes for every `run.seed`, picked by the new `data.split_seed`, and they are not the ones
  0.2.0 held out. Runs trained with 0.2.0 cannot be resumed or evaluated. Train them again, or keep 0.2.0 installed for
  them. Adding the new keys to their `config.yaml` scores them on episodes they trained on.
- A LeWM config of your own needs `data.split_seed` and `model.predictor_smoothed_dimension`. The shipped configs set
  them to 0 and 10. `data.test_fraction` is now an approximate share.
- `lewm/tworoom_LeWM` trains on windows of 4 frames, up from 2, and the first layer of LeWM's action encoder has 10
  units on Cube and Scene, down from 25. Both follow the authors' code.
- `eval <run> plan` gives other scores than 0.2.0. It plans 200 episodes by default, up from 50, which takes about four
  times as long, and `episodes=50` plans the first 50 of them. It draws other starts and random numbers for the same
  `seed`, and a PushT episode starts exactly at the recorded state, where the agent used to start up to 5 of the table's
  512 pixels away. Plan a run again before you compare it with a new one. A sweep skips a run whose old
  `result-plan*.json` has the same `episodes`, so delete those first.
- `planner=cem` and `planner=icem` divide by `topk - 1` instead of `topk` when they refit the spread of their plans,
  which changes their scores too. Use `topk=2` or more, because one plan has no spread.
- `state_probe` and `analysis` fit an angle as its sine and cosine, which changes `r2` and the `rollout_r2` metrics on
  PushT and Reacher. On one PushT run `r2_block_angle` went from 0.74 to 0.90 and `r2` from 0.70 to 0.72. Evaluate a run
  again before you compare it with a new one.
- `results` and the viewer average seeds only if they were evaluated at the same epoch and the same training step. One
  of the two used to be enough, so LeWM seeds trained with 0.2.0 get a row each.
- The table of `results` has the ends of the 95% interval in columns `low` and `high` in place of `±95%`.
- `result-linear.json` has the learning rate and weight decay the probe chose under `meta` instead of `metrics`, so
  `results` does not average them. `analysis.json` has no `column`.
- `bench` times the step in the method's own training loop and `peak_memory_mb` includes the diagnostics. Run it again
  before you compare with an older result. `loop_step_ms_median` is gone.
- `collect` gives other episodes for about 1 in 8 seeds of PushT and 2 in 100 of TwoRoom. Those TwoRoom episodes started
  at their goal, and most were saved as a success of one step.
- PushT's observation is its state, 7 numbers, with `state` and `proprio` in the info. It was a dictionary of the two.
- `python -m jepa_playground.eval` and the like do nothing. Use the `jepa-playground` command, also for a train module
  of your own that ends in `training.main(__doc__)`.
- A planner you add to `PLANNERS` receives a list of `torch.Generator`, one per episode, where `eval <run> plan` passed
  a single one. Draw the random numbers of each episode with its own.

### Added

- `jepa-playground import` turns the PushT, TwoRoom and Cube weights the LeWM authors publish into a run that `eval`,
  `results` and `view` read. A method of your own can support it with `import_weights`.
- The success rate of a single planning run has a 95% interval in `eval`, `results` and the viewer. It covers the
  episodes drawn, not another training seed. `result-plan.json` lists each episode with its start and outcome.
- `jepa-playground results --paired <a> <b>` compares two planning results from the same starts episode by episode, with
  a 95% interval of the difference and an exact McNemar test.
- `eval <run> analysis` reports how close the latents are to a standard normal (`gaussian_distance`), how evenly their
  variance is spread (`isotropy`) and how well they match the environment's factors of variation (`matched_pearson`,
  `trustworthiness`, `continuity`).
- `eval <run> agreement other=<run>` compares the latents of two runs on the same held-out frames, up to the order and
  sign of their dimensions, a rotation or a linear map.

### Changed

- The GPU memory of `eval <run> plan` does not grow with `episodes`, nor that of `collect policy=planner` with
  `num_envs`. Lower the new setting `batch_tokens` if it runs out.
- `results` and the viewer average seeds that differ only in `data.num_workers`, `eval.knn_every` or
  `logging.media_every`. A resume may change `eval.knn_every`.

### Fixed

- The kNN probe gives the right accuracy at a `temperature=` of about 0.011 and below, where it could report one far too
  low. Results at the default of 0.07 are unchanged.
- PushT no longer counts a T at a wrong angle as a success when the goal's angle is negative, as it is for half of the
  goals that `envs.make("pusht", ...)` draws.
- The arguments of an encoder, projector, prediction loss or target normalisation you register are settings in the
  config, such as `loss.huber_delta`. A run with such a setting in its config used to train with the part's default.
  Write the default in the run's `config.yaml`, and in your config, before you resume or evaluate it.
- `bench` reports the right data loader rate above 4 workers. It was about 1.6 times too high at 12, so `bottleneck`
  could say `model` when the data was slower.
- `data.fake_data=true` works at the shipped batch size of LeWM, V-JEPA and V-JEPA 2.
- Building the Kinetics-400 cache on Linux no longer hangs at about 1,000 videos or fails in a container with a small
  `/dev/shm`.
- `train` and `eval` on a Mac no longer wait up to 5 seconds for each data loader worker at the end.
- The "Results" table on the viewer's Compare screen leaves out the runs you untick. It used to average an unticked seed
  with the others. The viewer keeps loading after you leave several run pages before they have loaded.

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

[Unreleased]: https://github.com/darcywjoseph/jepa-playground/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/darcywjoseph/jepa-playground/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/darcywjoseph/jepa-playground/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/darcywjoseph/jepa-playground/releases/tag/v0.1.0
