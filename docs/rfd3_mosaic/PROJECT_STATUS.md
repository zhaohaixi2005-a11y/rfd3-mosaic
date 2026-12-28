# Choosing a Mosaic workflow

Updated 28 December 2026 · Research preview

| Goal | Entry point | Scope |
| --- | --- | --- |
| Explore random cyclic placements | [Cn contig guide](HOYEUNG_CONTIG_INPUT.md) | Two chains with one or more fixed ranges per side, n ≥ 3. |
| Use a declared placement or a central motif | [Quick start](QUICKSTART.md) | A task shares one starting pose across its diffusion samples. |
| Explore dihedral placements | [Dn pilot](EXPERIMENTAL_DIHEDRAL.md) | Experimental. Requires explicit connections and a height. The two cyclic components may remain disconnected. |
| Describe additional components or connections | [Explicit workflow](WORKFLOW_GUIDE.md) | The input declares the assembly and constraints. Support depends on the chosen combination. |
| Start from a complete scaffold | [Scaffold guide (中文)](COMPLETE_SCAFFOLD.zh-CN.md) | Experimental partial diffusion with separate input checks. |

## What to expect

- `prepare-poses` creates tasks. It records all draws in `pose_tasks.json`.
  A successful draw produces a YAML file. Only a separate `run` starts generation.
- The [two Mosaic backends](REPRESENTATIVE_MONOMER.md) share full-chain context.
  Full-copy is the recommended starting path; Pruned is retained as a comparison.
  Compatible C3 drag tasks use [padded BF16 with FP32 geometry](PADDED_INFERENCE.md).
  Native RFD3 remains the reference method; the archived diagrams are conceptual.
- The standard schedule has 50 noise levels and 49 denoiser calls.
  For compatible standard-memory random starts, rigid drag is on by default.
  Existing task files retain their own settings.
- A run exports generated structures and checks their geometry. Failed
  diagnostics remain visible. Sequence design and refolding are separate stages.

See [development status](../../DEVELOPMENT_STATUS.md) for validation limits
and [the archive](archive/README.md) for earlier results.
