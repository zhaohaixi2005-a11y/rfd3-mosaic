# Contributing to RFD3-Mosaic

RFD3-Mosaic is a research extension of Foundry/RFdiffusion3. Contributions are
welcome while the project is under active development.

## Repository guide

- **User entry points** · [First run](README.md#first-c3-example) and [workflow table](docs/rfd3_mosaic/PROJECT_STATUS.md).
- **Validation** · The checkout keeps experiment inputs under `experiments/` and site profiles under `configs/rfd3_mosaic/sites/`. See `experiments/README.md` for their roles. Both directories are excluded from distributions.
- **History** · [Archived comparisons](docs/rfd3_mosaic/archive/README.md) and `experiments/archive/` preserve earlier evidence. New examples belong in `examples/rfd3_mosaic/`.
- **Release checks** · [Validation limits](DEVELOPMENT_STATUS.md) and [release checklist](PUBLIC_RELEASE_CHECKLIST.md).

## Development setup

Follow the [installation guide](docs/rfd3_mosaic/INSTALLATION.md) to select the
integration branch, create a Python 3.12 environment and install the appropriate
PyTorch build. Then install the development dependencies from the checkout root:

```bash
python -m pip install -e ".[rfd3,dev]"
```

Keep the environment active for the Make targets. The public mirror is available
without access to the private laboratory repository.

## Change policy

- Preserve behavior of validated workflows unless the change is an explicit
  migration.
- Add focused regression tests for bug fixes and new compiler/runtime paths.
- Keep public configuration separate from site-specific deployment settings.
- Fail closed when geometry or execution semantics are ambiguous.
- Do not commit model checkpoints, credentials, run outputs or private
  filesystem paths.
- Record experimental maturity accurately; do not label CPU-only evidence as
  GPU validation.

## Validation

Run the Mosaic CPU tests:

```bash
make local-test
```

Before a release, include the RFD3 model regression tests as well:

```bash
DEBUG=false TYPE_CHECK=false NAN_CHECK=true CCD_MIRROR_PATH= PDB_MIRROR_PATH= \
  python -m pytest -q -rs tests/rfd3_mosaic/unit models/rfd3/tests
```

Use pytest for the full suite; `unittest discover` does not collect pytest-style
test functions. Review skips separately, particularly CUDA- and weight-dependent
checks.

Build and test the installable artifact:

```bash
make mosaic-release-smoke
```

GPU-dependent changes should additionally include a reproducible configuration
and the task-specific audit results. Results from any compatible execution
environment are acceptable; no institutional server is required.

## Formatting

```bash
python -m ruff check src models tests scripts/rfd3_mosaic
python -m ruff format --check src models tests scripts/rfd3_mosaic
git diff --check
```

## Upstream code

Changes to shared Foundry or RFD3 code should be narrowly scoped and clearly
identified. Preserve upstream license and attribution. If a change is broadly
useful outside Mosaic, consider proposing it independently to the upstream
Foundry project.

## Commit messages and code comments

Use a concise English subject in the form `type(scope): summary`. Start
the summary with an imperative verb and name the behavior or document
affected. Keep independent changes in separate commits. Use the body for
compatibility notes and the reason for a change.

- `docs(config): describe local and Slurm execution profiles`
- `test(packaging): verify the installed CLI resources`

Explain assumptions, invariants and exceptions in code comments. Keep
benchmark results and development history in the linked validation records.
Preserve source attributions and license notices.

## Pull requests

Use the agreed development branch or a descriptively named contributor branch.
Target the Mosaic integration branch for this preview; the repository's default
branch is not the current Mosaic release line.

Describe:

- the user-visible problem;
- the scientific or execution contract affected;
- tests added or updated;
- CPU and GPU evidence actually obtained;
- compatibility risks and any required migration.

Do not include private cluster paths, user names, credentials or unpublished
run artifacts in a public pull request.
