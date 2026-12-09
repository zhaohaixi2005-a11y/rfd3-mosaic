# Archived iterative geometry repair

The product now generates, applies the declared hard motif/symmetry constraints,
audits the actual output, and exports it. It does not repair C-alpha continuity,
peptide geometry, or covalent geometry, and does not roll back a failed repair.
Failed geometry remains a failed diagnostic; it is not replaced by another
prediction or another sampled pose.

## Recovering the historical implementation

The complete implementation, tests, and historical configuration are retained in
Git at `90c0a97560ccb2f20c1b8aaff20b3c0de8a92339`. `manifest.json` records the removed
modules and their SHA256 hashes. For example:

```sh
git show 90c0a97560ccb2f20c1b8aaff20b3c0de8a92339:models/rfd3/src/rfd3/inference/symmetry/covalent_geometry_repair.py
```

Use that commit in a separate checkout if reproducing historical repair results.
This directory contains provenance and historical explanations, not an alternative
runtime import path. The final-candidate refinement adapter and its repair-only
export certificate were also retired; ordinary predicted-identity binding,
post-projection geometry checks, and exported-CIF geometry audits remain active.

## Configuration migration

- `sampling.geometry_postprocess` supports only `check_only` (the default).
- `geometry_postprocess: repair` is rejected by schema and worker validation.
- Enabling any of `enable_generated_polymer_continuity_guidance`,
  `enable_generated_peptide_geometry_repair`,
  `enable_generated_covalent_geometry_repair`, or
  `enable_final_covalent_graph_refinement` raises an explicit migration error.
  These four false-valued fields are retained solely to accept existing
  check-only configurations. They do not select an implementation.
- Newly compiled inputs no longer emit `generated_polymer_continuity_guidance`.
  That compiler-generated advisory metadata in old inputs is not interpreted as
  an instruction to repair. An explicit enabled sampler switch still fails.
- The shared C-alpha target/tolerance values remain because the separate partial
  cylindrical conditioning feature also uses them. That feature, scaffold/pose
  construction, and optional packing/mobility guidance are outside this removal.
- Final audits and their thresholds are unchanged. No new quality-pass claim is
  implied by this cleanup, and sidechain diagnostics are not substituted for the
  separate backbone benchmark filters.

## Frozen benchmark

The LHD101-C3 paired-1000 benchmark stays pinned to `90c0a97`. Its source snapshot,
inputs, thresholds, and jobs are not migrated or restarted by this change. Both
Mosaic benchmark arms already disabled these repairs. This cleanup removes unused
implementations and ambiguous entry points; it is not evidence of a new speedup.
