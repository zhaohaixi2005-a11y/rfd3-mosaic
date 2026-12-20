# Choosing a Mosaic inference backend

Start with **full-copy**. Choose **decoder pruning** to evaluate a
representative output while retaining the surrounding chains as context.
The two methods can produce different trajectories. Compare them on the
same inputs before drawing conclusions about speed or quality.

| | Full-copy | Decoder-pruned |
| --- | --- | --- |
| Encoder and token transformer | All chains | All chains |
| Atom decoder | All query rows | Rows needed for the representative output, including dependencies on neighboring chains |
| Symmetry | Average predictions in a common frame, then expand | Expand the representative prediction |
| `execution_backend` | `explicit_all_copy` | `representative_monomer` |
| `representative_hidden_policy` | `independent` | `decoder_dependencies` |

The [C₃ diagrams](../../README.md#how-mosaic-works) show these differences
with a fixed seed. The name `representative_monomer` describes the output.
The rest of the assembly still participates in the model.

## Where the options apply

- [Cyclic random starts](HOYEUNG_CONTIG_INPUT.md) use the two-fragment
  contig shortcut for n ≥ 3. Select the backend in the template before
  preparation.
- [Experimental Dn starts](EXPERIMENTAL_DIHEDRAL.md) support both paths
  with explicit connections. The two cyclic components can remain disconnected.
- Pruning requires a single complete protein monomer orbit with corresponding
  atoms, tokens and fixed-motif masks. Partial diffusion, classifier-free
  guidance, ligands, multiple independent monomer orbits and polyhedral
  symmetry are outside this workflow.

## Memory and motion

Both modes default to standard memory and cache static atom-pair projections.
Neighbor context updates during sampling. Low-memory mode disables the cache.
For a task with rigid drag, disable drag before choosing low-memory mode.

New compatible random starts enable rigid drag by default. The interface
can translate as a unit. Existing tasks keep their declared settings.
Use `plan` to check the prepared task and inspect the run diagnostics for
the effective cache and decoder behavior.

## Inspecting results

Mosaic checks the generated coordinates without iterative repairs.
Review junctions, clashes and symmetry even when the interface itself is
preserved. The report keeps failed checks visible.

[Timing and numerical comparisons](archive/INFERENCE_2026-12-09.md#shared-cache-integration-2026-12-09) · [Repair migration](archive/iterative_geometry_repair/README.md)
