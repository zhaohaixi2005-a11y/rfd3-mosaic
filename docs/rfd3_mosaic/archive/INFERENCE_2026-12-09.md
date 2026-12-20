# Mosaic inference paths and experiment history

> Historical record. See [current scope](../PROJECT_STATUS.md) and [inference options](../REPRESENTATIVE_MONOMER.md) for the maintained behavior.

Set this in a supported Cn design:

```yaml
sampling:
  execution_backend: representative_monomer
  representative_hidden_policy: decoder_dependencies
  low_memory_mode: false
  cache_static_atom_pair_bias: true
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
Standard-memory all-copy inference is the default. The current optional path is
decoder dependency pruning with the explicit policy above. The older
`representative_monomer_c3.yaml` filename now selects that same policy and cache,
so following its preparation command does not select the earlier head-only mode.
Historical head-only, hidden-state-sharing and shared-FFN experiments remain
documented below for reproducibility; they are not the current recommended paths.

The public configuration now enables `sampling.cache_static_atom_pair_bias: true`
for either backend. This retains the immutable atom-pair bias projections within
one sampling run; it does not cache hidden states or neighbour indices. The
shared output field `static_atom_pair_bias_cache_diagnostics` reports effective
activation, hits, misses and retained projection bytes for both backends.
`low_memory_mode: true` automatically disables this cache; the `official_rfd3`
control also keeps it disabled. Standard memory and static caching are separate
choices, not a GPU memory-limit setting. Direct low-level sampler callers must
opt in; their default is unchanged.

Ready-to-edit configurations (set `output.root` before running):

- [All-copy, standard memory and cache](../../../examples/rfd3_mosaic/simple_interface_seed.yaml).
- [Decoder dependency pruning, standard memory and cache](../../../examples/rfd3_mosaic/simple_interface_seed_decoder_cached.yaml).

Both include the output-overhead optimization described below, keep 50
timesteps and preserve all final geometry checks. Disable only the extra cache
with `sampling.cache_static_atom_pair_bias: false`. Decoder pruning remains an
explicit choice via `representative_hidden_policy: decoder_dependencies` and
`execution_backend: representative_monomer`.

## Computation

Every diffusion step uses the current symmetry-expanded coordinates. Decoder
dependency pruning retains the full encoder and token-transformer updates and
the neighbour updates needed to produce the representative decoder output.
Unneeded decoder query rows are skipped. Hidden states are neither frozen nor
copied as identical channels between rotated neighbours. Coordinate and sequence
heads run on the representative monomer; coordinates expand through exact
symmetry transforms. This is not a monomer-sized neural network, and
representative predictions are not equivalent to averaging the full-copy
predictions. Query/output counts are reported separately in diagnostics.

## Default postprocessing

Mosaic supports only `sampling.geometry_postprocess: check_only`.
Iterative C-alpha continuity, peptide and covalent repair implementations have
been removed. Hard symmetry/fixed-motif projection and final geometry auditing
remain. Bad predictions are retained with failed diagnostics, without repair,
rollback to an earlier prediction, or replacement sampling. Explicit `repair`
or enabled legacy solver flags fail with a migration error. Disabled legacy
flags remain accepted for existing check-only inputs.

See the [archive and migration record](iterative_geometry_repair/README.md).

## Scope and remaining cost

- Protein-only Cn with n >= 2, one complete physical monomer orbit, and matching
  atom/token correspondence and fixed-motif masks across copies.
- Full-noise inference with orbit-average state, coupled noise and fixed-motif
  preservation. Nonzero representative IDs and permuted atom storage are supported.
- No CFG, partial diffusion, partial cylindrical network conditioning, Dn,
  polyhedral symmetry, multiple independent monomer orbits or ligands in this mode.
- Existing complete-scaffold and symmetric-generated-packing public restrictions
  still apply. Mobile-motif compatibility has not been validated on a trained model.
- Full token-pair encoding, attention-neighbour searches, sampler state/trajectory
  storage and output audits remain. Decoder dependency pruning skips only query
  rows not needed for the representative output; the earlier `independent`
  policy restricted just the coordinate and sequence heads.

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
all-copy as the default and all cache/pruning variants explicit experiments at
that stage of the investigation; see the later shared-cache integration below.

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

### Cache cause and output-overhead follow-up (2026-12-09)

H100 jobs 5999873 (16 outputs) and 5999894 (24 outputs), plus A40 job
18543008 (28 outputs), completed with a pinned native RFD3 and all-copy control
in every allocation. These remain two poses with diagnostic repeats, not 68
independent poses. Runtime source for the overhead optimization is `206562f`;
native remains `551a901`, uncached comparison `2c1c1c7`, and cache `4e4981b`.

The earlier sidechain failures should not be attributed directly to incorrect
cache arithmetic. H100 job 5999873 compared cached and uncached attention on
identical inputs at every denoiser call, including recycling: all 882 comparisons
were bitwise equal. Repeating the original `LinearEmbedWithPool` reduction on
identical CUDA inputs differed by up to 1.90735e-6. Enforcing deterministic
algorithms rejected `index_reduce_cuda`. This reduction also exists in pinned
upstream RFD3. See the [PyTorch CUDA reproducibility note](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.index_reduce_.html).

A benchmark-only intervention gathered atoms into fixed-order token slots and
summed them in a fixed order. With this intervention, cached and uncached pruning
matched bitwise at **all 49 calls in each of four complete trajectories on H100**:
coordinates, sequence logits, sequence indices and final coordinates. Repeats of
each fixed-order method also matched. A40 reproduced the four paired trajectory
matches. On identical network inputs, restoring the original reduction again
introduced discrepancies, while fixed-order repeats and cache-on/off comparisons
were exact. This identifies the reduction as a cause of the observed numerical
instability; it is not a general proof covering other inputs, hardware or kernels.
Fixed-order pooling is diagnostic code only, not a production default change.

The instability is not confined to small final-coordinate roundoff. In job
5999873, uncached decoder repeats shared the exact first-noise hash but differed
by 2.938/0.412 A in representative CA RMSD without alignment for poses 0/8, with
66/17 changed residue identities. All-copy repeats differed by 0.070/0.125 A.
These small repeat counts do not establish general comparative stability.

Cached pose 8 passed its sidechain audit in one rerun and failed in the other;
the failed residue differed from the preceding experiment. Switching back to
uncached pruning does not remove the underlying reduction nondeterminism.
At that stage the cache remained experimental and all-copy remained the public
default. The subsequent shared-cache integration below supersedes the cache
default after additional diagnosis and the user's explicit request to enable it.

The overhead change retains all checks and cutoffs. It computes the legacy
all-protein and backbone clash statistics from the same 256-row distance blocks,
instead of computing two complete dense distance matrices. Export auditing
reuses known residue-start positions rather than repeatedly searching the atom
list. Decoder dependency construction also omits its final, unused closure
expansion; every consumed query set remains unchanged.

Same-allocation warmed H100 job 5999894, seconds for poses 0 / 8:

| Method | Complete generation | Denoiser |
| --- | --- | --- |
| pinned native RFD3 | 9.442 / 8.141 | 7.218 / 6.335 |
| Mosaic all-copy | 10.334 / 8.868 | 7.109 / 6.213 |
| original decoder pruning | 9.885 / 8.463 | 6.506 / 5.762 |
| pruning with overhead optimization | 9.249 / 8.033 | 6.451 / 5.728 |

This is a 6.4% / 5.1% generation reduction for these cases. Legacy clash
statistics fell from 1.064 / 0.721 s to 0.482 / 0.352 s. The earlier ~1.57 s
wrapper category primarily contained CPU metrics and export geometry auditing,
not device transfer: transfer took ~0.0013 s. Input/features/initialization,
symmetry constraints, final geometry checks and file output remain active.
Queueing, model loading and pose preparation are excluded; phase hooks synchronize
CUDA and add measurement overhead. Native and Mosaic still differ in symmetry,
noise and fixed-motif semantics.

A40 total-time gains were only 0.4% / 0.7% (18.500 / 15.094 s to
18.425 / 14.985 s), so do not generalize the H100 percentages to other hosts.
Clash statistics still saved 0.630 / 0.464 s on A40, but the exclusive
publication/ledger phase increased from 1.136 / 1.603 s to 1.725 / 1.990 s,
offsetting most of that gain. This phase includes atomic result publication and
durable JSON ledger updates; it is separate from CIF serialization. The timing
identifies where the time went, not which filesystem operation caused it.
No durability or interrupted-run accounting behavior was removed.
Both benchmark batches compare before/after metric and export-audit dictionaries
on the exact same generated arrays; every field matched. Local validation passed
44 tests and 9 subtests, plus metric and audit equivalence on 16 exported CIFs.

This establishes preserved checking behavior, **not a general structure-quality
claim**. Both warmed optimized H100 cases had zero CA clashes and passed the
sidechain audit, but pose 8 failed absolute backbone auditing and had 15
nonadjacent heavy-atom clash pairs (the uncached comparator had 3). Pose 0 passed
those checks with zero such pairs. Nondeterministic trajectories and two poses
cannot resolve quality distributions. No folding validation was performed; no
repair or filtering gate was removed or loosened, and no experimental method was
promoted or pushed to the lab branch.

Evidence is in sibling review directories `cache-cause-20261209`,
`decoder-overhead-20261209` and `cache-a40-20261209`, including frozen manifests,
raw timings, full geometry diagnostics, exact-input checks and labeled CIFs.

### Shared cache integration (2026-12-09)

Runtime commit `9433171` makes the static atom-pair cache independent of decoder
pruning. Public Mosaic configuration enables it for both all-copy and pruning;
the low-level sampler still defaults off. Commit `f6b4344` exposes the effective
choice in CLI summaries and provides complete examples for both paths. The
all-copy backend remains the public default. Both cached paths are retained for
publication, with pruning selected explicitly. Generated sidechain flags are
retained as advisory evidence for downstream MPNN sequence design; MPNN has not
been run as part of this benchmark. Backbone and symmetry diagnostics remain.

The cache stores each atom attention block's `to_b(P_LL)` result and reuses it
across diffusion steps and recycling. A fresh cache is created for every sampling
run. A replaced initializer tensor invalidates its entries, including the
partial-conditioning path that rebuilds the initializer. Geometry, neighbour
selection, hidden states, token-pair features and the diffusion time input remain
dynamic. No precision change, hidden-state sharing or fixed-order pooling was
introduced in production.

The public YAML -> internal experiment -> resolved sampling -> sampler route was
checked for both examples with standard and low memory: all four cases selected
the intended backend, policy and effective cache setting. Reduced-network tests
also compare full-copy cache on/off coordinates, logits and sequence indices
bitwise, exercise repeated hits, and reject explicit caching with chunked atom
features. Existing geometry, output accounting and official-control routing
remain covered by regression tests.

Further cache expansion was not made: neighbour indices and hidden features
depend on the current diffusion state, and durable publication/ledger writes
provide interrupted-run accounting. The earlier distance-block optimization
already removes duplicate clash-distance calculation. This iteration stops at
sharing the proven static projection cache and retaining the existing overhead
optimization, rather than adding unvalidated approximations.

H100 job `6001354` completed all 30 outputs with exit code 0 in 7m28s. All five
methods ran in the same single-GPU allocation, with pinned native
`551a901`, runtime `9433171`, the same checkpoint, standard memory, FP32 and a
50-timestep schedule (49 network calls). For each of the two fixed poses, round
0 was a Mosaic fixed-order-pooling equivalence diagnostic (native warm-up);
rounds 1 and 2 used ordinary pooling for warmed performance. The native and
Mosaic noise/constraint semantics still differ. Complete-generation time excludes
queueing, model load and pose preparation and includes synchronized phase hooks.

Means over the two warmed repeats, seconds for poses 0 / 8:

| Method | Complete generation | Denoiser |
| --- | --- | --- |
| pinned native RFD3 | 9.830 / 8.322 | 7.493 / 6.498 |
| all-copy + overhead optimization | 10.203 / 8.632 | 7.221 / 6.309 |
| all-copy + overhead + cache | 9.251 / 7.997 | 6.250 / 5.643 |
| decoder pruning + overhead | 9.412 / 8.366 | 6.583 / 5.850 |
| decoder pruning + overhead + cache | 9.138 / 7.885 | 6.118 / 5.543 |

Cache-on reduced generation time by 9.3% / 7.4% for all-copy and 2.9% / 5.7%
for pruning in this batch. Cached pruning was only 1.2% / 1.4% faster than
cached all-copy; the pose-0 repeat ranges overlap. This supports retaining
all-copy as the default and pruning as an option, not a broad ranking of quality
or throughput from two poses.

For both backends and both poses, fixed-order-pooling cache-on/off runs matched
bitwise at all 49 steps for coordinates, sequence logits and indices, and in the
final coordinates (maximum absolute difference 0 A). These four comparisons
verify the tested cache reuse, not deterministic ordinary CUDA trajectories.
Every cached run recorded six misses and 435 hits. Retained projection storage
was 3.106 / 2.103 GB, but peak allocated GPU memory was unchanged at 29.019 /
20.111 GB. Peak reserved memory was likewise unchanged by enabling the cache:
30.428 / 21.164 GB for all-copy and 30.432 / 21.169 GB for pruning. Extra retained
cache bytes do not necessarily increase the run's earlier memory peak; larger
inputs still require their own memory assessment.

All 24 Mosaic outputs had zero interchain CA clashes; native pose 8 had 27 in
each repeat. This is not an all-atom quality pass. In the four warmed cases per
Mosaic method, absolute backbone checks passed 1/4 for uncached all-copy, 2/4 for
cached all-copy, 3/4 for uncached pruning and 1/4 for cached pruning. Sidechain
checks passed 4/4, 4/4, 4/4 and 3/4 respectively. Cached pruning pose 0 failed
sidechain checking in performance repeat 1; its two warmed heavy-atom clash
counts were 12 and 18, versus 9/9 for cached all-copy. All these failures remain
in the archive and index. The fixed-order cache pairs are identical despite
ordinary-pooling trajectory differences, but these small samples do not establish
equal quality distributions. No downstream folding validation was performed.

Frozen plans, source/input manifests, raw timing records, public configuration
validation, full geometry metadata and the labeled 30-CIF archive are in
`rfd3-mosaic-review/shared-cache-20261209` beside the repository. These are two
poses with method/repeat/diagnostic labels, not 30 independent starting poses.
The portable [benchmark record](../validation/shared_cache_20261209.json) is tracked
in this repository and includes all 30 output hashes, individual timings and
geometry flags, warmed statistics and the four cache equivalence comparisons.

Publication validation passed 1,565 CPU tests and 365 subtests; one CUDA-only
test was skipped on the CPU host. All 25 public documents passed the surface
check. The full regression exposed a branch-local `dataclasses.replace` import
that shadowed the existing module import in full-copy scaffold/transport paths;
the redundant import was removed. Existing scaffold and reference-transport
regressions now pass. This import-scope fix does not alter the benchmarked
LHD101 fixed-pose calculations; the GPU record retains its exact runtime hash.
