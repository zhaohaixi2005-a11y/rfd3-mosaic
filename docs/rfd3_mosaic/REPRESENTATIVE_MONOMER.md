# Experimental representative-monomer inference

Set this in a supported Cn design:

```yaml
sampling:
  execution_backend: representative_monomer
  timesteps: 50
```

For the Ho-Yeung LHD101/C3 preparation workflow, use the supplied example:

```sh
rfd3-mosaic prepare-poses examples/rfd3_mosaic/representative_monomer_c3.yaml --output-dir ./monomer-poses --count 1000
rfd3-mosaic run ./monomer-poses/trial-0000/mosaic.yaml
```

Pose preparation preserves the selected backend in every emitted task. It does
not launch generation jobs. The existing default backend remains
`explicit_all_copy`; choosing the experimental mode is explicit.

## Computation

Each diffusion step receives the full symmetry-expanded coordinates. In the
atom attention encoder, diffusion token transformer and atom attention decoder,
only the representative monomer supplies query rows and receives attention and
transition updates. All copies supply keys, values and geometric pair context,
subject to the existing attention-neighbour selection. The coordinate and
sequence heads run on the representative monomer only. Their predictions are
copied through the declared symmetry transforms before sampler updates and
full-assembly checks.

After each attention-and-transition block, updated representative hidden states
are broadcast to every copy using verified atom/token orbit correspondence. The
next block therefore reads current neighbour states instead of frozen ones. This
applies to the atom encoder, token transformer and atom decoder, including recycling.
Per-copy coordinates, conditioning and geometric pair features remain distinct.
The token/pair encoder and atom/token upcasting and downcasting still process all copies.

Hidden channels have no known rotation transformation law: copying them is an
explicit approximation, especially for features encoded from Cartesian positions.
It must not be described as mathematically equivalent to all-copy inference.

This is **not an exact factorization of the pretrained all-copy model**. It
changes information flow, even though it uses the same learned parameters and
adds no checkpoint parameters. Neither matching quality nor a speedup is assumed.

## Scope and remaining cost

- Protein-only Cn with n >= 2, one complete physical monomer orbit, and matching
  atom/token correspondence and fixed-motif masks across copies.
- Full-noise inference with orbit-average state, coupled noise and fixed-motif
  preservation. Nonzero representative IDs and permuted atom storage are supported.
- No CFG, partial diffusion, partial cylindrical network conditioning, Dn,
  polyhedral symmetry, multiple independent monomer orbits or ligands in this mode.
- Existing complete-scaffold and symmetric-generated-packing public restrictions
  still apply. Mobile-motif compatibility has not been validated on a trained model.
- Full token-pair encoding, attention-neighbour distance searches, key/value
  projections, sampler state/trajectory storage, geometry guidance and output
  audits remain. C3 query-row reduction does **not** imply threefold end-to-end
  acceleration or monomer-sized total memory.

Native CPU preflight validates the selected orbit after feature construction,
before loading weights. Output JSON retains `representative_monomer_diagnostics`,
including query/context atom and token counts and the experimental status.

## Validation boundary

CPU tests exercise the native RFD3 layers and a reduced-size, randomly initialized
denoiser with recycling in dense and chunked modes. They check selected-row
attention equivalence, neighbour influence, actual query/transition/head row
counts, symmetric coordinate/sequence expansion, and native feature construction
for LHD101 and both Ho-Yeung neighbour directions. These are software contracts,
not trained-checkpoint quality or GPU performance results.

Before changing the production default, compare both backends on the same GPU,
checkpoint, pose, diffusion seed, 50-step schedule and precision. Separate model
loading, input encoding, denoising and output/audit timings. Keep failures in the
comparison and inspect backbone continuity, clashes, preserved motifs, symmetry,
interface geometry and downstream sequence/refolding results.

## LHD101 GPU smoke observation (2026-12-08)

Two fixed Ho-Yeung poses (0 and 8), diffusion seed 42, 50 scheduled times
(49 denoiser calls), the same checkpoint and H100 were compared. The frozen
neighbour control had 129/72 interchain CA pairs below 3 A; per-block hidden
state broadcast had 150/30. Broadcast therefore did not reliably remove
clashes and must not be promoted as a validated quality fix.

A benchmark-only control updated all hidden rows with each copy's own geometry,
while keeping representative-only coordinate/sequence heads. Both outputs had
zero interchain CA pairs below 3 A. This retains all-copy hidden computation;
it is not evidence that hidden-state computation can be restricted to a monomer
without quality loss. Vectorized pair construction reduced its denoising time
to 19.2/16.1 seconds; complete inference took 80.2/56.6 seconds because physical
geometry repair remained expensive. Zero CA clashes does not certify all-atom
geometry, sequence designability or refolding.

Exclusive phase profiling of the frozen controls found 55.87/29.93 seconds in
CPU covalent geometry repair, compared with 10.33/9.37 seconds in denoising.
These are newly instrumented replays, not retrospective subdivisions of earlier
runs. The experimental backend and the all-copy production default remain
separate. Neither single-step numerical agreement nor two-pose smoke results
establish broad quality equivalence.
