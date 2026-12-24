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

It trains each method for a few steps on the CPU with the code of `origin/main` and with yours, and fails if a shipped
setting, a logged metric or a final weight differs. Fetch first, as it uses the `origin/main` you have. Name a metric you
add or remove on purpose with `--ignore`, and check by hand anything listed as `SKIPPED` or `NOT COMPARED`. Runs on real
data need the datasets in `data/`, or in the folder given by `--data`.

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
