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

Every new performance batch must include pinned, unmodified upstream RFD3,
Mosaic standard-memory all-copy, and each proposed accelerator in the same GPU
allocation. An older native timing from another batch is not a replacement.
Record upstream/source/checkpoint digests, input coordinates and lengths, seed,
50-step schedule, precision, actual noise hashes, and warm-up boundaries.
Upstream symmetry/noise/finalization semantics differ from Mosaic: disclose
those differences rather than claiming equal noisy tensors or identical tasks.

Quality preservation is the primary acceptance criterion; speed alone cannot
promote a method. Retain failures and separate fixed-pose smoke evidence from
cohort-level backbone/interface and downstream sequence/refolding validation.
Before changing the production default, compare on the same GPU,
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

`representative_hidden_policy: decoder_cached` adds a sampling-run-local cache
of atom encoder/decoder pair-bias projections to decoder dependency pruning.
Only immutable initializer `P_LL` is cached; noisy coordinates, attention-neighbour
indices, hidden states and time-dependent token-pair features are recomputed.
This requires standard memory, eval mode and disabled gradients. Cache entries
retain tensor identity and track ordinary tensor/weight versions and autocast
dtype. Inference tensors have no version counter, so their initializer immutability
is a caller contract. A fresh representative context isolates every sampling run.
The cache retains additional full atom-pair bias tensors and may increase memory;
trained-checkpoint quality, memory and speed must be measured before promotion.

H100 job 5999593 tested pinned upstream RFD3, all-copy, original decoder pruning,
and cached pruning in one allocation with exclusive phase instrumentation. Warmed
generation/denoiser seconds for poses 0 and 8 were:

| Method | Generation (0 / 8) | Denoiser (0 / 8) |
| --- | --- | --- |
| upstream RFD3 | 9.624 / 8.304 | 7.367 / 6.474 |
| Mosaic all-copy | 10.834 / 9.019 | 7.365 / 6.338 |
| decoder pruning | 9.866 / 8.679 | 6.561 / 5.826 |
| cached decoder pruning | 9.518 / 8.482 | 6.186 / 5.600 |

Compare within this instrumented batch; model loading and pose preparation are
excluded. Native noise and symmetry semantics remain different. All three Mosaic
methods shared first-noise hashes per pose. The cache had 6 misses and 435 hits
per design. It retained 3.106/2.103 GB of projected biases, but the measured peak
allocated memory remained 29.009/20.101 GB in this test. It is not a low-memory
optimization. All 36 exact-input atom-attention comparisons at denoiser calls
1 and 40 (including recycling) had zero output difference. CPU checks passed
(17 tests, 9 subtests).

Quality remains a promotion blocker: although all Mosaic warm cases had zero CA
clashes and zero CA-distance outliers, cached pose 8 had a CB-CG2 bond of 1.363 A
against the audit CCD target 1.529 A, repeated in the three symmetry copies. Both
cached rounds failed its sidechain audit; both uncached decoder rounds passed it.
This small experiment cannot attribute the difference causally to caching, but
does not establish preserved quality. Cached pose 0 also failed absolute backbone
auditing, as did the uncached decoder. No folding validation was performed. Keep
all-copy as the default and all cache/pruning variants explicit experiments.

For cached pose 0, exclusive times were 6.184 s denoising, 0.785 s input/features
and initialization, 0.410 s sampler/symmetry/constraints, 0.368 s final geometry
and identity checks, 1.571 s model-call wrapper/output conversion, and 0.181 s
file writing, plus small publication/bookkeeping costs. The wrapper category
includes device transfers and output conversion, not just file I/O. All three
iterative repair functions had zero calls. The phase accounting remainder was
below 0.002 s for each warmed case.

H100 checkpoint experiment 5999320 used fixed LHD101 poses 0/8, seed 42,
standard memory, 50 scheduled times (49 denoiser calls), and no iterative repairs.
The second, warmed round measured the following seconds (pose 0 / pose 8):

| Policy | Complete generation | Denoiser | Interchain CA pairs < 3 A |
| --- | --- | --- | --- |
| all-copy | 10.456 / 8.969 | 7.178 / 6.291 | 0 / 0 |
| independent representative heads | 10.704 / 9.065 | 7.236 / 6.357 | 0 / 0 |
| decoder dependencies | 9.819 / 8.538 | 6.567 / 5.856 | 0 / 0 |
| token FFN sharing | 10.969 / 9.133 | 7.358 / 6.464 | 36 / 51 |

Generation includes input processing, sampling, geometry auditing and CIF output;
model loading, queue time and pose preparation are excluded. These are two-pose
smoke timings, not a statistically established throughput improvement. The
decoder variant saved 4.8–6.1% versus all-copy generation and 5.8–8.3% versus
independent representative heads. It retains full encoder/token computation.
At the first call, pose 0 decoder query counts were 5682, 5329, 1896 out of 5688
atoms: early layers still need almost all neighbours. Query counts vary by step.

The two first-round decoder cases aborted on a 1e-4 full-forward comparison;
14 of 16 planned structures were generated. Follow-up job 5999366 generated both
decoder cases while recording discrepancies instead of aborting. Importantly,
repeating the independent full forward on identical inputs also failed this
threshold: first-call coordinate maxima were 0.00305/0.00952 A. TF32 was already
disabled. Thus these comparisons neither establish numerical equivalence nor
attribute the discrepancies uniquely to pruning. Sequence-logit differences also
remain measurable.

Follow-up job 5999380 isolates the decoder with identical input tensors at
denoiser calls 1 and 40, including both recycling passes. Pose 8 representative
atom/token outputs match exactly in those checks. Pose 0 atom states pass
`atol=rtol=1e-4` (maximum absolute difference 1.07e-4, RMS at most 3.01e-6),
but token states do not: maximum absolute difference 9.77e-4, RMS at most 2.93e-5.
These small decoder discrepancies support the dependency approach but do not
establish strict full-network numerical equivalence. Both additional structures
have zero CA clashes and zero CA distance outliers. Across the main experiment
and two diagnostic follow-ups, 18 structures were generated and two aborted
cases remain in the results ledger. Diagnostic forward calls are excluded from
the warmed performance table above.

Both warmed decoder structures have zero CA distance outliers at 3.3–4.3 A,
but fail absolute backbone geometry auditing; the nonadjacent heavy-atom pair
counts below 2 A are 6/3. Neither CA checks nor two successful repeats certify
folding or broad quality equivalence. Token FFN sharing failed the clash screen
in both rounds and is not a production speedup.
