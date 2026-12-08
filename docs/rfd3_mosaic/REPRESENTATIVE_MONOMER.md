# Experimental representative-monomer inference

Set this in a supported Cn design:

```yaml
sampling:
  execution_backend: representative_monomer
  low_memory_mode: false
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
Standard-memory all-copy inference is the default. This experimental backend
supports standard or low-memory mode and normally updates every neighbour's hidden states;
it is not a demonstrated single-monomer network speedup.

## Computation

Every diffusion step uses the current symmetry-expanded coordinates. All neighbour
hidden states update in every encoder, token-transformer and decoder block with
their own geometric conditioning. Hidden states are neither frozen nor copied
as identical channels between rotated neighbours. Standard-memory inference reuses full atom-pair features; low-memory
inference uses the vectorized query-row implementation. Coordinate and sequence heads run only on
the representative monomer; coordinates expand through exact symmetry transforms.

This retains all-copy hidden-state computation. It is not a monomer-sized neural
network, and master-only predictions are not equivalent to averaging independent
all-copy predictions. Query/output counts are reported separately in diagnostics.

## Default postprocessing

Public Mosaic runs default to `sampling.geometry_postprocess: check_only`.
The final C-alpha continuity, peptide and covalent repair solvers do not run.
Hard symmetry/fixed-motif projection and final geometry auditing remain. A bad
prediction is retained with failed geometry diagnostics; generation is not a
claim that geometry passed. Explicit `geometry_postprocess: repair` restores the
previous optional repair stages. Native low-level sampler flags remain available
for existing research scripts; public preflight and execution share dispatch.

## Scope and remaining cost

- Protein-only Cn with n >= 2, one complete physical monomer orbit, and matching
  atom/token correspondence and fixed-motif masks across copies.
- Full-noise inference with orbit-average state, coupled noise and fixed-motif
  preservation. Nonzero representative IDs and permuted atom storage are supported.
- No CFG, partial diffusion, partial cylindrical network conditioning, Dn,
  polyhedral symmetry, multiple independent monomer orbits or ligands in this mode.
- Existing complete-scaffold and symmetric-generated-packing public restrictions
  still apply. Mobile-motif compatibility has not been validated on a trained model.
- Full token-pair encoding, attention-neighbour searches and hidden-state updates,
  sampler state/trajectory storage and output audits remain. Only the coordinate
  and sequence output heads are restricted to a representative monomer.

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

## Earlier hidden-state ablation (2026-12-08)

The broadcast implementation described below was an experiment and has been
replaced by independent neighbour updates in the current inference path.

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

## Experimental orbit-tied hidden updates

The native sampler has an opt-in research setting
`representative_hidden_policy: copy|residual` with the
`representative_monomer` backend. The default remains `independent`.
These settings are not enabled by ordinary public tasks. Both restrict attention
queries and feed-forward transitions to one verified monomer orbit. Every block
then either copies its resulting hidden states or adds its hidden-state increment
to each neighbour's own states. Keys/values, conditioning, pair encoding, pooling
and decoder upcasting still cover the assembly. No architecture weights change.

Neither policy is an exact rotation-equivariant factorization of pretrained RFD3.
In particular, copying a hidden-state increment does not establish that the
increment transforms correctly under rotation. Quality and timing must be measured
against standard-memory all-copy inference before considering promotion.

Initial H100 checkpoint smoke tests (two LHD101 poses, 50 scheduled times,
two rounds) found interchain CA clashes under both `copy` and `residual`.
The independent-neighbour and all-copy controls had no such clashes. These
policies remain failed-quality research ablations, not production accelerators.
Standard-memory mode is supported by the representative backend; earlier
benchmark configuration used low-memory mode, but it is not required.

## Decoder dependency pruning and token-only FFN sharing

`representative_hidden_policy: decoder_dependencies` retains independent encoder
and token-transformer states. It computes the backward closure of atom-attention
neighbours needed by the representative outputs through the decoder. Decoder
queries outside this closure are skipped; consumed neighbour states are computed
independently, never replaced by copied states. Per-token upcast/downcast and
complete representative tokens are required. In exact arithmetic this preserves
the independent-heads output, not the all-copy averaged output. Floating-point
kernel differences and complete sampled trajectories still require verification.

`representative_hidden_policy: token_ffn` is a separate approximation: attention
updates stay independent, but token-transformer FFN increments are computed on
the representative and added to each copy. Atom encoder/decoder remain independent.
This opt-in prototype supports standard memory only and is not an exact reuse.
Neither experiment changes the public default.
