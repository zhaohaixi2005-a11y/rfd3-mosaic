# Historical experiment inputs

- [diagnostics/](diagnostics/) contains older comparisons and exploratory
  inputs with no current repository references at the time of migration.
- [superseded/](superseded/README.md) contains inputs with maintained replacements.

For a historical path of the form `experiments/<filename>.yaml` that moved
in the December 2026 cleanup, use `experiments/archive/diagnostics/<filename>.yaml`.
The input references were adjusted to preserve the original structure paths.
External scripts that refer to the old filenames need the same path change.
Use the original Git revision for exact historical replay.

Current validation uses the [developer inputs](../README.md).
User examples live in [examples/rfd3_mosaic](../../examples/rfd3_mosaic/).
