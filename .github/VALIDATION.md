# Continuous integration

The checks listed on a commit depend on the triggering event and target
branch. Each workflow defines its own triggers.

| Workflow | Scope |
| --- | --- |
| [Mosaic release checks](workflows/mosaic-release.yml) | Runs the Mosaic CPU unit tests, measures coverage, checks tracked files and documentation links, and tests the installed wheel outside the checkout. |
| [Static analysis and tests](workflows/test.yaml) | Runs mypy and the shared and model-specific CPU tests as separate jobs. |
| [Code style](workflows/lint_production.yaml) | Checks formatting and lint rules using the Ruff version pinned in the project configuration. |
| [RF3 integration](workflows/test_integration.yaml) | Runs RF3 integration tests with a model checkpoint. |
| [Documentation](workflows/documentation.yml) | Builds the Sphinx site. Deployment runs only on pushes to the production branch. |

The Mosaic packaging check uses a placeholder checkpoint. A passing check
verifies installation and CLI resources. GPU inference and scientific
validation require separate evidence.

See the [contributing guide](../CONTRIBUTING.md) for local checks and the
[release checklist](../PUBLIC_RELEASE_CHECKLIST.md) for publication requirements.
