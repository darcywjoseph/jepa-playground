# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- A config file that leaves out a key of its variant's shipped config is refused when it is read. It used to fail
  when training first needed the key, which could be after an epoch.
- I-JEPA and V-JEPA masks cut to the smallest in the batch keep a random subset of their tokens. They used to keep
  the first ones, so the context came mostly from the top rows and the first frames. Runs train on different masks
  than before.
- A new run is refused in a directory that holds a checkpoint but no `config.yaml`, where it used to continue from that
  checkpoint.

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

[Unreleased]: https://github.com/darcywjoseph/jepa-playground/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/darcywjoseph/jepa-playground/releases/tag/v0.1.0
