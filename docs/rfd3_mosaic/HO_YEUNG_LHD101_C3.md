# Ho-Yeung LHD101 C3 initializer

This branch ports the starting-layout algorithm from the [public Ho-Yeung
interface-seed source](https://github.com/Khmelinskaia-Lab/RFdiffusion_interfaceseed/blob/e429babbd32ba64394eb1039a3ff952c0f0560c9/rfdiffusion/inference/model_runners.py#L311-L445).
The BSD notice is in [HO_YEUNG_INITIALIZER_BSD_NOTICE.txt](HO_YEUNG_INITIALIZER_BSD_NOTICE.txt).
The original benchmark was scoped to the published LHD101 C3 interface and two
exact input-file encodings. The public preparation route now also accepts
[Cn contigs with multiple ranges per side](HOYEUNG_CONTIG_INPUT.md), while retaining the original
LHD101/C3 draw sequence. The public source revision is not the historical
`1479db7` variant.

```sh
rfd3-mosaic prepare-poses examples/rfd3_mosaic/hoyeung_contig_cn.yaml --output-dir ./lhd101-poses --count 1000 --seed 0
rfd3-mosaic run ./lhd101-poses/trial-0000/mosaic.yaml
```

Run the other emitted YAMLs the same way on this public base. Each design gets
one fresh draw: integer Euler angles, an x translation, one of two C3 neighbors,
and one integer linker length reused across its three copies. No candidate pool,
rank, top-k, deduplication or failed-attempt replacement is used. The ledger
preserves individual draw IDs and failures. Pose RNG is independent of Mosaic's
diffusion RNG. This is an initialization change, not a replacement of the
RFdiffusion3 diffusion process or output gates. It does not promise conformational
quality, successful generation, or parity with the original RFdiffusion model.

The laboratory branch defaults to `--method hoyeung --count 1000`.
Preparation writes 1000 independent pose tasks and a ledger; it does not launch
1000 GPU jobs. Explicit smaller counts are supported for smoke checks. Counts up
to 4096 are supported. This is 1000 unranked draws, not a best-of-1000 shortlist.

For other two-chain protein interfaces with cyclic symmetry, use the
[contig input guide](HOYEUNG_CONTIG_INPUT.md). For the separate geometry-ranking
workflow, select the retained generic method (subject to its own capabilities):

```sh
rfd3-mosaic prepare-poses design.yaml --method geometry --output-dir ./poses --candidates 1000 --count 4
```

The generic method requires an explicitly variable pose distribution. Its default
candidate budget is now 1000. Unsupported Ho-Yeung inputs fail explicitly; there
is no silent fallback to a different initializer. Neither method runs diffusion.

Mosaic defaults and the supplied public examples now use `timesteps: 50`.
An explicit timestep count in an existing design is preserved during pose
preparation; set it to 50 when using a previously saved 200-step configuration.

The current pipeline is **interface seed -> Ho-Yeung pose initialization ->
frozen per-pose task -> Mosaic/RFD3 diffusion -> complete C3 CIF**. Compatible
C3 drag tasks now use standard memory, 50 noise levels, padded BF16, FP32
geometry and early-stop drag, with the legacy pair-bias cache disabled:

- Default full-copy: `hoyeung_contig_cn.yaml` in the command above.
- Pruned comparison: copy that template and set
  `execution_backend: representative_monomer` and
  `representative_hidden_policy: decoder_dependencies` in `sampling`.

Pose preparation preserves the chosen backend, hidden policy and cache settings
in every emitted task. The older `simple_interface_seed.yaml`,
`simple_interface_seed_decoder_cached.yaml` and `representative_monomer_c3.yaml`
examples explicitly keep legacy cache settings for historical comparisons.
See [padded inference](PADDED_INFERENCE.md) for current defaults. Earlier head-only,
hidden-state-sharing and shared-FFN modes are historical experiments, not the
recommended pipeline. See [the two inference paths](REPRESENTATIVE_MONOMER.md).
MPNN and downstream folding validation remain subsequent stages.

## Optional rigid drag

New standard-memory C3 pose tasks use drag by default with both supported
backends. For a fixed placement set `sampling.enable_rigid_drag` to
`false` in the template. The switch affects diffusion only. Existing direct
runs and the initial random draw are unchanged. Active drag updates refresh
conditioning for the moved atom pairs before denoising. The model
reuses fixed sequence-neighbour information within a trajectory and repeats
the spatial search at each step. Legacy cached attention biases are refreshed
only when that cache is enabled. See [padded inference](PADDED_INFERENCE.md)
for C3 and the [experimental Dn settings](EXPERIMENTAL_DIHEDRAL.md#inference-options)
for the separate dihedral path.

## Preparation readiness check (2026-12-08)

The implementation evaluated on that date prepared 1000/1000 tasks with 1000 distinct
coordinate digests. All retained one design per pose, 50 timesteps, standard
memory, all-copy execution and check-only geometry postprocessing. The neighbour
directions were +1 for 510 draws and -1 for 490; linker lengths covered 70–100.
Eight predetermined samples (0, 8, 1, 9, 100, 250, 500, 999) passed native runtime
feature/sampler preflight and preserved the expected seed point sets within
0.000844 A after compilation. Initializer/pose tests passed (14 tests, 4 subtests).

This verifies usable initialization and task handoff for the pinned LHD101/C3
input. It does not mean all 1000 tasks have passed runtime preflight or diffusion,
that the poses have been ranked by design success, or that the original RFD1
sampling and downstream sequence/refolding workflow has been reproduced.
