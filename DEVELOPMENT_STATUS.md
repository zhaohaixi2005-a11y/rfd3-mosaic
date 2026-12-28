# RFD3-Mosaic development status

Updated 28 December 2026 · Research preview

[Start here](README.md#getting-started) · [Supported workflows](docs/rfd3_mosaic/PROJECT_STATUS.md) · [Developer guide](CONTRIBUTING.md)

Mosaic generates symmetric backbones and reports structural checks. The
[workflow table](docs/rfd3_mosaic/PROJECT_STATUS.md) distinguishes the
cyclic shortcut, experimental dihedral starts and explicit designs.

The recommended starting workflow is full-copy C3 with padded BF16, FP32
geometry and early-stop rigid drag. Pruned remains available as a comparison
under the same protocol. Neither configuration is presented as superior to
Native RFD3 in speed or design quality.

## Current verification

The December 28 review used Python 3.12, PyTorch 2.11.0 and AtomWorks 3.0.4.
The inference implementation is unchanged from commit
`fc2799c996fd7685f2e0fb64decdb1e212cb13bf`.

- The Mosaic and RFD3 CPU suites passed **2,016 tests and 492 subtests**, with
  **50 skips** for platform-specific or opt-in tests. This includes CUDA,
  Metal and checkpoint-dependent cases that were not run in the CPU review.
- The worked tutorial prepared and validated its single C3 input: 2,988 atoms,
  483 residues and three protein chains. The batch tutorial prepared all three
  requested starts. These commands did not run diffusion.
- Follow-up checks cover saved-task switches to static padded and legacy
  low-memory execution for both full-copy and Pruned. CLI memory overrides
  are revalidated, equivalent public boolean values select the same defaults,
  and checkpoint diagnostics resolve profile-relative paths consistently
  with execution.
- The code and maintained Python helpers pass Ruff checks. Public documentation
  links and deployment boundaries are checked by `check_public_surface.py`.
- Prior GPU acceptance and benchmark scope are recorded in
  [padded inference](docs/rfd3_mosaic/PADDED_INFERENCE.md#validation-provenance).
  The publication review did not rerun GPU inference.

The integration branch's push checks do not currently run the complete CPU
suite. The existing release workflow also uses `unittest discover`, which omits
pytest-style functions. Use the full pytest command in
[Contributing](CONTRIBUTING.md#validation) for release verification; a successful
documentation workflow is not a substitute.

## What the checks cover

| Check | Evidence | Limit |
| --- | --- | --- |
| Installation and packaging | A wheel installed outside the checkout can read bundled examples, profiles and compatibility data. | The smoke test uses a placeholder checkpoint. |
| CPU tests | Configuration, compilation, numerical checks, replay and reporting. | These tests do not measure trained-model quality. |
| GPU evaluation | A recorded run tests a particular input, checkpoint, device and set of sampling options. | Results need separate review for other inputs and symmetries. |
| Output audit | Geometry diagnostics describe the generated coordinates. | Folding, binding and assembly stability require independent evidence. |

## Before a stable public release

The preview is distributed from the named integration branch; installations
must record their commit. A stable public release additionally needs the
fixture provenance and redistribution records listed in the
[release checklist](PUBLIC_RELEASE_CHECKLIST.md), a review of historical
repository contents, and a versioned release with complete CI coverage.
Passing software checks does not complete those publication records.

## Research scope

The compiler also contains paths for T, O and I symmetry, quotient orbits,
multiple interface identities and mixed multiplicities. These have narrower
validation than the standard cyclic workflow. Automatic discovery of the
assembly architecture remains outside the supported workflow.

For changes to the compiler or sampler, preserve reproducible inputs and
report CPU and GPU evidence separately. See the [release checklist](PUBLIC_RELEASE_CHECKLIST.md)
and [historical records](docs/rfd3_mosaic/archive/README.md).
