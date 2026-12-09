# Contributing

## Set up

Install from the source checkout ([docs/installation.md](docs/installation.md#steps)):

```
uv sync --group doc   # the default group dev (pytest, pytest-xdist, ruff) and the group doc (Sphinx)
```

`uv run` builds the C++ core again after a change under `cpp/` or to `CMakeLists.txt`.

## Checks

```
uv run pytest -q -n 16             # the tests; a test on real data skips where its data is absent
uv run ruff check                  # the lint
uv run sphinx-build -W docs _html  # the docs
```

The tests on real data read their data from the `ROTO_*` environment variables
([docs/development.md](docs/development.md#tests)). A change of a reader or of the solver also runs those tests.

CI (`.github/workflows/ci.yml`) runs two jobs on `ubuntu-24.04` for every push and pull request to main: `ruff check`,
and the install with the C++ core, the tests without real data, the docs build (`sphinx-build -W`) and `uv build`.

## Rules

- A change that keeps the formulation keeps the `qpos` of every output bit for bit, and every info field except the
  times and `versions`. A change of the formulation names the outputs it changes and why.
- Every commit keeps the README and `docs/` true: a commit that changes what they state also edits that text.
- Docs state what the code is, for a reader who has not seen earlier versions. The code carries no docstrings and no
  comments, but for a pragma, a license note, or a hazard the code cannot show.
- One part per commit. The subject is an imperative sentence ("Add ...", "Describe ..."), and the body says why.
- A change that a user can see adds a line to the top section of [CHANGELOG.md](CHANGELOG.md).
