# Choosing a Mosaic inference backend

Start with **full-copy**. Keep **decoder pruning** as a comparison to evaluate a
representative output while retaining the surrounding chains as context.
The two methods can produce different trajectories. Compare them on the
same inputs before drawing conclusions about speed or quality.

| | Full-copy | Decoder-pruned |
| --- | --- | --- |
| Encoder and token transformer | All chains | All chains |
| Atom decoder, padded path | All query rows | Full rows in earlier blocks; representative queries in the final block, with full-assembly keys and values |
| Atom decoder, legacy path | All query rows | Rows needed for the representative output, including dependencies on neighboring chains |
| Symmetry | Average predictions in a common frame, then expand | Expand the representative prediction |
| `execution_backend` | `explicit_all_copy` | `representative_monomer` |
| `representative_hidden_policy` | `independent` | `decoder_dependencies` |

The name `representative_monomer` describes the output. The rest of the assembly
still participates in the model. In the padded path, representative coordinates
are expanded in FP32 after every recycle. The [historical C₃ diagrams](../../README.md#historical-method-illustrations)
show the earlier fixed-seed, legacy implementation; they do not show padded
final-block pruning.

## Where the options apply

- [Cyclic random starts](HOYEUNG_CONTIG_INPUT.md) support one or more fixed
  ranges per side for n ≥ 3. Select the backend in the template before
  preparation.
- [Experimental Dn starts](EXPERIMENTAL_DIHEDRAL.md) support both paths
  with explicit connections. The two cyclic components can remain disconnected.
- Pruning requires a single complete protein monomer orbit with corresponding
  atoms, tokens and fixed-motif masks. Partial diffusion, classifier-free
  guidance, ligands, multiple independent monomer orbits and polyhedral
  symmetry are outside this workflow.

## Memory and motion

Compatible standard-memory C3 drag tasks use padded BF16 in both modes, with
FP32 geometry, early-stop drag and the legacy atom-pair cache disabled.
Full-copy remains the default; selecting Pruned does not change the drag
schedule. See [padded inference](PADDED_INFERENCE.md) for the exact scope.

Static tasks and other symmetry groups retain their existing legacy defaults.
The legacy path can cache static atom-pair projections while neighbor context
updates during sampling. An explicit legacy cache setting selects that path.
Low-memory mode disables this cache and requires drag to be disabled.

New compatible random starts enable rigid drag by default. The interface
can translate as a unit. Existing tasks keep their declared settings.
Use `plan` to check the prepared task and inspect the run diagnostics for
the effective cache and decoder behavior.

## Inspecting results

Mosaic checks the generated coordinates without iterative repairs.
Review junctions, clashes and symmetry even when the interface itself is
preserved. The report keeps failed checks visible.

[Timing and numerical comparisons](archive/INFERENCE_2026-12-09.md#shared-cache-integration-2026-12-09) · [Repair migration](archive/iterative_geometry_repair/README.md)
