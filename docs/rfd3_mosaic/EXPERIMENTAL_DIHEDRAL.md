# Experimental Dn initialization pilot

This opt-in path prepares one rigid two-fragment interface orbit under Dn
(n >= 2). The standard-memory default is full-copy inference with rigid drag.
The second example [uses decoder pruning with rigid drag](../../examples/rfd3_mosaic/experimental_dihedral_decoder_drag.yaml).
Both paths are experimental. The geometry checks below apply to every mode.

```bash
rfd3-mosaic prepare-poses examples/rfd3_mosaic/experimental_dihedral_seed.yaml \
  --method experimental-dihedral --dihedral-height 25 \
  --count 4 --seed 0 --output-dir ./d3-pilot
```

Edit `symmetry: D2` in a copy of the example for the four-copy D2 case.
D3 has six copies. Use the explicit `generation` and `constraints` syntax in
this example; the Cn `contig` shorthand is not extended by this pilot.

`--count` is the number of requested random draws (1–4,096); the experimental
default is four. No failures are replaced. Each task starts with one diffusion
sample and 50 timesteps. Preparation does not run inference. Run the resulting
task with `rfd3-mosaic run ./d3-pilot/trial-0000/mosaic.yaml` in a configured
GPU environment after validating its geometry.

`--dihedral-height` is required and is the nonnegative distance in angstroms
from the origin plane to the complete seed centroid plane. Seed centroids are
placed at z = +height and z = -height. This is not the gap between protein
surfaces and not a measure of binding. The principal axis is z and the
secondary two-fold axis is x, matching the public compiler. Every copy is a
proper rotation; there is no reflection or change to protein chirality.

Rotations, radial shifts and linker draws retain the Cn initializer's random
draw convention. The added height is a user-selected parameter; this Dn
extension is not represented as the author's original sampling distribution.

## Inference options

Choose either pair of settings under `sampling` in the template before
preparing poses. The drag switch works independently for both pairs.

| Mode | execution_backend | representative_hidden_policy |
| --- | --- | --- |
| Full copy | `explicit_all_copy` | `independent` |
| Pruned decoder | `representative_monomer` | `decoder_dependencies` |

Set `sampling.enable_rigid_drag` to `false` before preparation to keep the initial placement fixed.
Keep the two fragments in one fixed coordinate group. Their atoms move as a
single rigid body. Leave `low_memory_mode` off for drag. Full-noise,
coupled exact symmetry, one pure-protein monomer orbit and one complete
seed orbit are required. Legacy pose mobility and CFG are incompatible.

The pruned decoder evaluates the rows needed by the representative output
and expands its coordinates across all 2n copies. The encoder and token
layers still see the full assembly. Numeric trajectories can differ from
full-copy inference.

The Dn implementation extends the Ho-Yeung Cα rule to two cyclic components.
A common translation in the reference frame is rotated into each interface
copy. The two components cannot move independently. No change to the
sequence or internal shape of the seed is intended. With 50 schedule points
there are 49 denoiser calls. Drag starts on the second call and updates
conditioning 48 times. For the standard dense Cn and Dn checkpoint,
the first call computes all pair features. Later calls update the atom pairs
of affected tokens and the corresponding cached attention biases. Each
refresh uses the current absolute coordinates, preserving the full token
pooling order. Coordinates, neighbour searches and denoising still run at
every step. The cache belongs to one sampling trajectory.

With drag, the standard Cn and Dn paths reuse sequence-neighbour masks
and their sorted required keys within one trajectory. Distances, spatial
neighbour choices and inter-chain keys are computed anew at every call.
The sequence cache holds at most four entries. A change in token indices,
chain IDs, masks, device, distance dtype or neighbour budget requires a new
matching entry. Check `sequence_cache_hits` and `sequence_cache_misses` in
the drag diagnostics.

For lower-level sampler comparisons, set `cache_drag_sequence_neighbours=false`
to rebuild the sequence masks. Set `incremental_dn_drag=false` or
`incremental_cn_drag=false` to request full feature recomputation for that
symmetry family. Full recomputation also applies to initializers with an atom
transformer or 1D inputs that directly embed moving motif coordinates.
Disabling the pair bias cache alone leaves the other optimizations active.

Check `hoyeung_drag_diagnostics.incremental_refreshes` against
`conditioning_refreshes` (48 for the 50-point schedule). The
`static_atom_pair_bias_cache_diagnostics.block_updates` counter reports
individual projection updates across attention layers. Use
`representative_monomer_diagnostics` to confirm decoder pruning. Compare
each intact interface to its input after rigid alignment. Report the joint
initial-pose deviation separately. Always check linker continuity even if
interface RMSD is low.

## Connectivity limit

The declared linker follows the cyclic subgroup separately in each coset.
Consequently, the preserved seed interfaces connect two distinct components.
For D2 these are two dimers; for D3 these are two three-membered rings. A
generated scaffold may form additional contacts, but the input does not
require a binding interface between those components. Dn-symmetric coordinates
alone do not demonstrate a stable connected Dn oligomer.

The preparation ledger records the two prescribed components explicitly.
Check all-atom seed preservation, symmetry, chain continuity, intra/inter-chain
clashes, and cross-component contacts after inference. Contact counts are
geometry diagnostics, not proof of binding or folding. A connected Dn design
protocol needs an explicit inter-component interface or an independently
validated interface-generation objective.

The present pilot's small-batch CPU geometry results and GPU submission status
must be reported separately. A successful input compile is not a generated
backbone. No legacy repair or sampler fallback is enabled.

## Multi-chain neighbour-search optimization

The experimental branch batches inter-chain nearest-neighbour selection in
256-query blocks instead of looping over every atom. Candidate masks, key
budgets and padding are retained; ambiguous distance ties use the original
compact candidate selection. This affects the existing more-than-three-chain
branch (including C4+), not the C3 route.

Nine CPU/CUDA tests passed. A D2 trajectory verified exact neighbour indices
on all 147 calls. Same-A40 FP32 trials reduced engine time from 115.9 to 35.5 s
for D2 p0000 and from 157.8 to 52.5 s for D3 p0004. Both old and new Mosaic
outputs passed the basic backbone checks. These are two previously passing
inputs, not a quality-distribution benchmark. Their output coordinates were
not identical (whole-assembly CA RMSD without alignment 2.30 and 1.49 A);
the cause of that variation has not been isolated.

This runtime optimization does not add an inter-component binding interface.
It does not resolve the connectivity limit described above.
