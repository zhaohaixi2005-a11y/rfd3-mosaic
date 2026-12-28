# Ho-Yeung-style interface seed input

Use `contig` to specify one rigid interface between two input chains for
cyclic symmetry Cn with n ≥ 3. Each side can contain one or more fixed
fragments. List them in the intended N-to-C order and specify a generated
linker length between each successive pair.

```yaml
name: my-interface-c4
input: /path/to/interface.pdb
symmetry: C4
contig: Y211-241/70-100/X165-194
sampling:
  timesteps: 50
  execution_backend: explicit_all_copy
  low_memory_mode: false
  cache_static_atom_pair_bias: true
resources:
  profile: local
output:
  root: ./runs
  campaign: my-interface-c4
```

- `X` means input chain **A**, and `Y` means input chain **B**, following
  Ho Yeung's convention. Other alphabetic chain IDs can be used
  directly. X and Y are reserved aliases in this shorthand.
- `Y211-241/70-100/X165-194` means B211–241, then 70–100 new residues,
  then A165–194. This connects the C terminus of the first selected fragment
  to the N terminus of the second selected fragment.
- `X165-194/80/Y211-241` reverses the sequence order and fixes the linker
  length at 80 residues. Reversing order does not reverse residue order within
  a fragment.
- Brackets around the single string are optional. Mosaic supports a subset
  of RFdiffusion contig syntax.
- Do not also supply `generation`, `constraints`, or an assembly graph.
  Generated task YAMLs contain the expanded, explicit representation.

## Discontinuous motifs

The [discontinuous C3 example](../../examples/rfd3_mosaic/discontinuous_contig_cn.yaml)
keeps two ranges from each side of the interface. Copy it with
`rfd3-mosaic examples --copy discontinuous-cn --output split.yaml`.

```yaml
contig: Y211-220/5/Y226-241/70-100/X165-174/5/X180-194
```

Mosaic preserves all four fragments as one rigid interface. It skips the input
coordinates of B221–225 and A175–179 and generates five residues at each gap.
A linker of 70–100 residues connects B226–241 in copy k to A165–174 in a
neighboring copy. Both shorter links stay within their respective copies.

Use non-overlapping ranges and change input chains exactly once. A single
range on either side is fine. Each linker needs a positive length or inclusive
range. Mosaic never infers its length from the skipped residue numbers.

The separate `resolve` workflow also accepts comma-separated ranges for a
participant in a single binary interface, such as `A165-174,A180-194`.
It orders each side by input residue number and applies `generation.length`
to every link. This requires a full cyclic orbit. Use the slash-delimited
`contig` above when the gaps and the bridge need different lengths.

## Prepare random starts, then run

See the [worked C3 example](WORKED_EXAMPLE.md) for a single draw or
[batch runs](BATCH_RUNS.md) for task records, submission and retries.

From the repository root, after installing the Mosaic environment:

```bash
rfd3-mosaic prepare-poses examples/rfd3_mosaic/hoyeung_contig_cn.yaml \
  --output-dir /path/to/new-pose-batch --count 200 --seed 0
```

`--count` is user-controlled: the current supported range is 1–4,096 per batch.
The default of 1,000 matches the historical benchmark; it is neither a required
experiment size nor a promise of 1,000 successful structures. For example, use
`--count 10` for a small preparation batch, `--count 200` as above, or
`--count 2000` for a larger batch.

This example draws 200 independent initializations and saves each one without ranking,
replacement, or deduplication. Every draw records its random seed, rotation,
translation, linker lengths, selected orbit offset, and expected pre-model seed
coordinates. This command prepares inputs; it does not run GPU diffusion or
filter out infeasible poses. Every staged draw must still pass compilation and
runtime geometry checks.

Each prepared task starts with `sampling.designs: 1`. To generate multiple
diffusion samples from the same prepared pose, edit that task's
`sampling.designs` before running it. Pose count and diffusion samples per pose
are different controls. Preparation alone does not launch the batch, MPNN, or
refolding. The manifest reports requested draws and preparation outcomes;
infeasible draws are not silently replaced to reach a target success count.

For separate non-overlapping batches, use a new output directory and a disjoint
`--seed` interval: each draw uses `seed + index`. For example, two 200-pose
batches can start at seeds 0 and 200. The software refuses an existing output
directory instead of overwriting it.

For a first GPU smoke test, use the generated task:

```bash
rfd3-mosaic run /path/to/new-pose-batch/trial-0000/mosaic.yaml
```

The initializer samples three independent integer Euler angles in [−180, 180]
degrees and an integer x translation in [20, 30] Å. The rotations use the
original coordinate frame and sample orientations nonuniformly. Symmetry
copies use 360/n degree increments.

To choose between adjacent copies, the initializer compares mean backbone
N-atom positions across all selected ranges on each side. This heuristic
does not guarantee a feasible linker. It draws the bridge length first,
then the same-side lengths in N-to-C order, uniformly within their inclusive
bounds. In explicit YAML, linkers sharing a `tie_group` get one draw from
the intersection of their ranges.

In `pose_tasks.json`, `from_selector` and `to_selector` identify the fragments
across the chain transition. Each attempt's `linker_length` and `orbit_offset`
describe that bridge from copy k to copy k + offset. The historical
`B_to_A_orbit_offset` alias appears only for B-to-A connections. For multiple
linkers, `fragment_selectors` and each attempt's `linker_lengths` follow the
contig order. The zero-based `bridge_index` identifies the crossing linker
(index 1 in the example above).

## Scope and validation

Supported in this input/preparation route:

- One rigid interface with one or more fixed ranges on each of two chains.
- Pure standard protein residues with complete N, CA, C, O atoms in each selected
  residue; missing selected residues and insertion codes are rejected.
- PDB or mmCIF (including `.pdb.gz`/`.cif.gz`); mmCIF selections use
  `label_asym_id` and `label_seq_id`, the same identifiers as the compiler.
- Cyclic Cn with n >= 3, using the standard z axis and origin.
- Either chain order. Extra unselected atoms in the input do not influence the
  random pose center or the neighbor choice.

C2, Dn, T/O/I, multiple independent seed orbits, terminal extensions, and chain
breaks are not enabled by this shorthand. For Dn, use the
[experimental Dn guide](EXPERIMENTAL_DIHEDRAL.md) with one fragment per side.

## Choose whether the interface can move

For standard-memory full-copy and pruned decoder runs with one fixed interface
group, `prepare-poses` enables rigid drag by default in newly generated tasks.
All fixed fragments move together during diffusion. Check the linker junctions
in the output even if the interface itself is preserved. To keep the initial
placement fixed, add the following field to the existing sampling section.

```yaml
sampling:
  enable_rigid_drag: false
```

The CLI and `pose_tasks.json` report the resolved setting. Low-memory runs
default to fixed placement. Existing tasks run as written. The random draw
is independent of this switch.

For decoder-dependency pruning, replace the sampling backend settings with:

```yaml
sampling:
  timesteps: 50
  execution_backend: representative_monomer
  representative_hidden_policy: decoder_dependencies
  low_memory_mode: false
```

Compatible C3 drag tasks resolve to padded BF16 and early-stop drag for both
backends when network/cache options are omitted. An explicit legacy cache keeps
the legacy network. See [padded inference](PADDED_INFERENCE.md) for the complete
configuration and supported scope; other symmetry groups retain their defaults.

CPU regression tests cover C3/C4/C5/C6, both sequence orders, other chain names,
selected subranges, mmCIF label IDs, incomplete backbones, and legacy input
compatibility. These checks validate input expansion and compiled seed geometry;
they do not constitute a new GPU quality benchmark for other seeds or symmetries.

Existing explicit `generation`/`constraints` YAMLs remain supported. The legacy
LHD101/C3 draw sequence, atom order, and expected coordinates are preserved.
The SHA-256 input whitelist remains only in the historical `read_lhd101` helper;
the public preparation path validates the selected structure instead.
