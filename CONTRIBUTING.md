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
5. Once the release is out, set `main` to the next development version with `uv version <version>`, such as
   `0.4.0.dev0` after `0.3.0`, so an install from source does not report the released version.
