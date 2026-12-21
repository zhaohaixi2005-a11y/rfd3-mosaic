# Developer validation inputs

This directory contains regression fixtures and benchmark definitions.
Both the wheel and source distribution exclude these files. For supported
user workflows, see the [Mosaic documentation](../docs/rfd3_mosaic/README.md)
and [packaged examples](../examples/rfd3_mosaic/).

| Location | Purpose |
| --- | --- |
| Top-level YAML files | Inputs used by maintained launchers and regression tests. The [release validation script](../scripts/rfd3_mosaic/submit_gpu_release_gates.py) selects the subset used for release checks. |
| [Decision validation](decision_validation/README.md) | Controlled comparisons of decision rules. |
| [Fixed seed validation](fixed_seed_validation/README.md) | Checks with a shared starting placement. |
| [LHD101 benchmark](LHD101_BENCHMARK.md) | Benchmark-specific notes. |
| [Archive](archive/README.md) | Earlier diagnostic inputs and superseded configurations. |

A hardware name in a filename records a test environment. Keep site-specific
settings in [deployment profiles](../configs/rfd3_mosaic/sites/lrz/README.md)
and machine-local overrides. Do not commit run outputs, credentials or personal paths.
