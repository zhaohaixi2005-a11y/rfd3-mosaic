# RFD3-Mosaic development status

Updated 20 December 2026 · Research preview

[Start here](README.md#getting-started) · [Supported workflows](docs/rfd3_mosaic/PROJECT_STATUS.md) · [Developer guide](CONTRIBUTING.md)

Mosaic generates symmetric backbones and reports structural checks. The
[workflow table](docs/rfd3_mosaic/PROJECT_STATUS.md) distinguishes the
cyclic shortcut, experimental dihedral starts and explicit designs.

## What the checks cover

| Check | Evidence | Limit |
| --- | --- | --- |
| Installation and packaging | A wheel installed outside the checkout can read bundled examples, profiles and compatibility data. | The smoke test uses a placeholder checkpoint. |
| CPU tests | Configuration, compilation, numerical checks, replay and reporting. | These tests do not measure trained-model quality. |
| GPU evaluation | A recorded run tests a particular input, checkpoint, device and set of sampling options. | Results need separate review for other inputs and symmetries. |
| Output audit | Geometry diagnostics describe the generated coordinates. | Folding, binding and assembly stability require independent evidence. |

## Research scope

The compiler also contains paths for T, O and I symmetry, quotient orbits,
multiple interface identities and mixed multiplicities. These have narrower
validation than the standard cyclic workflow. Automatic discovery of the
assembly architecture remains outside the supported workflow.

For changes to the compiler or sampler, preserve reproducible inputs and
report CPU and GPU evidence separately. See the [release checklist](PUBLIC_RELEASE_CHECKLIST.md)
and [historical records](docs/rfd3_mosaic/archive/README.md).
