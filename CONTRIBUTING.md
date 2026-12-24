# Contributing

## Setup

```
uv sync
uvx pre-commit install
```

## Checks

CI runs these on every pull request:

```
uv lock --check
uvx pre-commit run --all-files
uv run mypy
uv run pytest -q --cov
```

Coverage must stay at 85% or above. CI also builds the wheel and runs the command and the smoke tests against it.

CI does not check that a refactor leaves training as it was. Run this before opening one, or any other change that
should move no number:

```
uv run python tests/identity.py
```

It trains each method for a few steps on the CPU with the code of `origin/main` and with yours, once with the parts it
ships with and again with other regularisers, targets and masks. It fails if a logged metric or a final weight differs,
or if only one side logs a metric. Name a metric you add or remove on purpose with `--ignore`. Weights are matched by
name, or by value alone if any was renamed, and each line says which.

It also trains on CIFAR-10, CIFAR-100, Imagenette, Kinetics-400, PushT and TwoRoom if they are in `data/`, or in the
folder `--data` gives. A run whose dataset is missing is skipped, which is no failure, and the last lines name it. The
code that reads that dataset is then unchecked.

It fails if a value in a shipped config differs. A config file or key that only one side has is no failure, but the
last lines name it under `NOT COMPARED` with its value. Check those by hand.

Fetch first, as it compares with the `origin/main` you have.

If you add a run or a setting to the script, give every number of the run a value of its own, and not 0, 1 or one that
ships. Otherwise code that reads the wrong setting trains to the same numbers. The script and its tests fail a run that
breaks this.

Add a line under `## [Unreleased]` in `CHANGELOG.md` for any change a user would notice.

## Release

1. CI is green on `main`.
2. Set the new version in `pyproject.toml` with `uv version <version>`.
3. In `CHANGELOG.md`, rename `## [Unreleased]` to `## [<version>]`, add a new empty `## [Unreleased]` above it, and
   update the links at the bottom.
4. Commit that on `main`, then tag and push:

   ```
   git tag v<version>
   git push origin v<version>
   ```

The Release workflow checks that the tag matches `pyproject.toml` and that the changelog has a section for it,
publishes to PyPI through trusted publishing, and creates the GitHub release with that section as its notes.
