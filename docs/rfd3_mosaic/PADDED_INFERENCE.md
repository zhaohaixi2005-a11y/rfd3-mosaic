# Padded inference and C3 drag defaults

Mosaic runs Foundry's padded denoiser inside its own sampling loop. The network
uses BF16 mixed precision; coordinates, symmetry frames, rigid drag, orbit
projections and Euler updates remain FP32. This preserves Mosaic's interface
motion and constraint handling while using the upstream compiled network.

## Use the selected configuration

```bash
rfd3-mosaic examples --copy default-c3-drag --output design.yaml
rfd3-mosaic plan design.yaml
```

The [example](../../examples/rfd3_mosaic/default_c3_drag.yaml) explicitly records
the configuration used for the latest C3 benchmark:

```yaml
sampling:
  timesteps: 50
  enable_rigid_drag: true
  mosaic_denoiser_backend: padded
  mosaic_network_precision: bf16-mixed
  execution_backend: explicit_all_copy
  low_memory_mode: false
  cache_static_atom_pair_bias: false
  drag_schedule: early_stop
  drag_pair_pooling: full
  drag_transport: none
  dump_trajectories: false
```

For Pruned, keep those settings and replace the execution options with:

```yaml
  execution_backend: representative_monomer
  representative_hidden_policy: decoder_dependencies
```

Compatible C3 drag requests receive these network, cache and drag defaults when
the corresponding fields are omitted. Public designs, prepared random poses
and single-orbit interface-seed experiments share the resolver. Explicit values
are preserved. Fully resolved saved requests retain their recorded settings.
Static tasks, other symmetry groups, partial diffusion and low-memory requests
retain their existing defaults. An explicit legacy backend or legacy pair-bias
cache keeps the legacy network selection.

## Switch an existing task

Prepared tasks record all resolved settings. To disable drag in an existing
task, change these fields together; denoising can still use padded BF16:

```yaml
  enable_rigid_drag: false
  drag_schedule: constant
  drag_pair_pooling: full
  drag_transport: none
```

For low-memory inference, also set `mosaic_denoiser_backend: legacy` and
`mosaic_network_precision: 32-true`, then use `--low-memory` or set
`low_memory_mode: true`. The CLI rejects a low-memory override that conflicts
with padded inference or rigid drag. It does not silently change the recorded
sampling protocol.

## What changes during sampling

At 50 noise levels there are 49 denoiser calls and 48 possible drag updates.
`early_stop` applies the first 24 updates and then keeps the conditioning target
fixed. Every denoising step still applies the existing constraint checks and
projections. Each active drag refreshes network conditioning before denoising.
The half-run cutoff is the selected experimental protocol, not a proven optimum.

`constant` retains all 48 updates; `linear_decay` scales their strength from one
to zero. Equal sums of motion scales do not imply equal physical displacement.
For a historical comparison, explicitly restore `legacy`, `32-true`,
`constant`, and the original cache, input and seed settings.

Full pooling remains the default. `affected_tokens` pooling and
`sequence_linear` drag transport remain optional ablation settings. Compact
pooling can change floating-point reductions. Transport moves generated
residues along sequence-interpolated translations; it does not guarantee
peptide geometry or eliminate clashes.

Pruned uses a static decoder-dependency superset: earlier decoder blocks keep
all atom rows, and the last block computes representative query rows. Key/value
states, the encoder, token network and pooling remain full. Coordinates are
expanded in FP32 after every recycle. This is a bounded decoder optimization;
it does not promise a speedup for every input length.

## Supported scope and records

- Padded execution requires full noise, standard memory, at most three physical
  chains, batch size one, `inference_mode=fast`, and `symmetry_state_mode=orbit_average`.
  It supports full-copy and representative decoder-dependency execution.
- CFG, changing cylindrical conditioning masks, the legacy pair-bias cache,
  partial diffusion and separate eager CUDA graphs are rejected. Other Mosaic
  workflows can continue through the legacy backend.
- Atom/token shapes are exact. Different lengths can trigger compilation;
  compilation warm-up must be reported separately from warm generation time.
- Prediction metadata distinguishes trainer, network and geometry precision,
  and labels this path `mosaic_padded`. BF16 can change generated coordinates
  even with the same seed; conversion to FP32 cannot recover network rounding.
- `dump_trajectories: false` avoids retaining noisy and denoised coordinate
  trajectories. Drag diagnostics still record applied motif translations and
  schedule counts. Those records describe conditioning motion, not the full
  generated structure at every step. Enable trajectory output before a run
  when those coordinates are required; missing trajectories are not zero motion.

## Validation provenance

The runtime originates from the December 25 frozen benchmark source, based on
Foundry integration commit `9e59ce885b4846c06586c37cf0880e0da9db035e`.
Its source-manifest SHA-256 is
`c6b03081843b1e87a4f9ec1f9256de5bc6f3cc8d529bb159135225969f4a356a`.
The padded GPU acceptance covered full-copy and Pruned, two seeds and same-seed
repeats. The subsequent comparison retained 968 valid poses per method from
1,000 attempted preparations, with Native as the third method.

Release checks cover the public configuration entry points, network precision,
conditioning refresh, pruned dependencies, orbit geometry, Native routing and
wheel installation. The experiment entry point also accepts the validated
Pruned configuration. CPU regression results establish these software contracts;
they do not establish CUDA performance or superiority to Native. Benchmark
outputs and machine-specific execution files are distributed separately.
