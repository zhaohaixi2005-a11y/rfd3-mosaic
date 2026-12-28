# RFD3-Mosaic quick start

**First time using Mosaic?** Follow the [worked C3 example](WORKED_EXAMPLE.md)
to try a random start with the bundled input.

**Already have a pose?** Use the three steps below to create a task from your
own input. One task shares a starting pose across its diffusion samples.
If you already have a prepared YAML file, [go directly to step 2](#2-run).

This guide assumes the [installation and checkpoint setup](INSTALLATION.md)
are complete. It does not depend on a particular institution or GPU model.

## Check the installation once

```bash
rfd3-mosaic doctor --profile local
```

`doctor` checks the Python environment, RFD3 imports, execution profile and
checkpoint without running inference. `local` means direct execution on the
current compatible machine or allocated compute node.

## 1. Create a task

For a supplied interface whose internal geometry must remain fixed:

```bash
rfd3-mosaic init my-design.yaml \
  --input interface-seed.pdb \
  --side-a A20-35 \
  --side-b B40-55 \
  --symmetry C3 \
  --designs 50
```

Replace the input path and residue selectors with your own seed. Review the
generation lengths in `my-design.yaml`: they specify how many residues RFD3
will generate between the declared endpoints. Both interface sides form one
joint-rigid seed. The default adjacent-copy connection joins opposite sides
of neighbouring seeds, preserving the supplied interface itself.

`init` infers the supplied-interface task from both side selectors. For a
single motif that needs a new interface, use `--motif-selector A12-20` instead
of the two side selectors. An explicit `--task` remains optional; conflicting
selector forms are rejected.

The generated YAML keeps the scientific declaration, the explicit motion
policy and changed high-level preferences. Omitted preferences use their
normal defaults. It is the file to edit for subsequent runs.

The short supplied-interface initializer supports Cn. Dn and multiple seed
connection patterns require an explicit assembly graph; see the
[user workflow guide](WORKFLOW_GUIDE.md). Mosaic does not infer an assembly
architecture from the structure alone.

## 2. Run

```bash
rfd3-mosaic run my-design.yaml
```

The direct, locked-pose task created above uses standard-memory, all-copy
inference (`low_memory_mode: false`, `execution_backend: explicit_all_copy`),
with 50 timesteps and legacy static atom-pair bias caching. This differs from
compatible C3 rigid-drag tasks, which select padded BF16 and disable the legacy
cache. Inspect `plan my-design.yaml` for the resolved settings.

| Path | Sampling configuration |
| --- | --- |
| All-copy (default) | `execution_backend: explicit_all_copy` |
| Decoder dependency pruning (comparison, [scope](REPRESENTATIVE_MONOMER.md)) | `execution_backend: representative_monomer` and `representative_hidden_policy: decoder_dependencies` |

The static legacy examples below explicitly use `low_memory_mode: false` and
`cache_static_atom_pair_bias: true`. The cache reuses fixed atom-pair projections within each trajectory; neighbour
geometry and hidden states still update at every step. It does not change the
GPU memory limit. Ready-to-edit examples are
[all-copy](../../examples/rfd3_mosaic/simple_interface_seed.yaml) and
[decoder pruning](../../examples/rfd3_mosaic/simple_interface_seed_decoder_cached.yaml).
Both write under `./runs` relative to the YAML. Use `--run-root` to choose
a different location. See the
[matched timing and numerical checks](archive/INFERENCE_2026-12-09.md#shared-cache-integration-2026-12-09)
for the historical tested scope. Use the [current C3 drag configuration](PADDED_INFERENCE.md)
for padded BF16; copying a legacy cache setting into that configuration selects
the legacy path instead.

For a prepared task with rigid drag, disable drag and reset its schedule;
for a padded task, also select the legacy network before using low-memory
mode. The [configuration switches](PADDED_INFERENCE.md#switch-an-existing-task)
list the fields to change together. For the static legacy example above, use

```bash
rfd3-mosaic run my-design.yaml --low-memory
```

This saves GPU memory but may increase runtime and automatically disables the
extra static cache. The flag overrides
`sampling.low_memory_mode` in the YAML for this run. Use `--no-low-memory`
to force standard memory for an older YAML that explicitly enables it.
Both flags also work with `plan`, `validate`, and `render`.

`run` validates the declaration and freezes its compiled input before
inference. Standalone `plan my-design.yaml` and `validate my-design.yaml` are
available for inspection and diagnosis; they are optional steps.
`plan` gives a short task summary; `plan my-design.yaml --details` adds
compiler and guidance details. The CPU `validate` checks include the native
sampler guard and feature pipeline, without loading model weights or running
the model.

For a Slurm site, create and edit a profile once, then pass it to `run`:

```bash
rfd3-mosaic profiles --copy-slurm my-cluster.yaml
rfd3-mosaic run my-design.yaml --profile my-cluster.yaml
```

Follow the [profile setup instructions](INSTALLATION.md) to set the account,
partition, environment and checkpoint before submitting.

## 3. Read the report and structures

```bash
rfd3-mosaic report RUN_ID_OR_DIRECTORY
```

Use the run ID or directory printed by `run`. `status RUN_ID_OR_DIRECTORY`
shows progress. Completed structures appear incrementally as plain CIFs in
`generated_structures_cif/`; the finished run also provides a structure-only
ZIP. The report separates generated outputs, geometry-contract checks and
advisory measurements. A generated structure is not yet proof of folding or
experimental success; flagged outputs remain available for inspection.

For backbone candidates intended for downstream MPNN sequence design, generated
sidechain checks remain advisory diagnostics rather than a release blocker for
these two inference paths. MPNN is a subsequent stage, not automatically run by
this command. Backbone, fixed-motif, symmetry and clash diagnostics remain
available; this policy does not mark failed geometry as passed.

## Motion for tasks created by `init`

The switches below apply to `init`. For random starts, see
[the separate drag setting](HOYEUNG_CONTIG_INPUT.md#choose-whether-the-interface-can-move).

- `--component-motion locked` is the default: the chosen seed pose stays fixed.
- `--component-motion guided` allows bounded, guided motion of the whole seed.
- `--component-motion free` allows bounded SE(3) motion of the whole seed.

These choices preserve the complete seed's internal geometry. All 50 designs
in the example share their initial pose; mobile designs may end in different
poses. To explore different starting poses, declare a pose distribution and
use `prepare-poses` to create separate tasks. Renaming a task does not change
its pose. `replicates_per_pose` is deprecated; sharing is automatic. See
[task pose rules](TASK_POSES.zh-CN.md).

## Further options

Use `rfd3-mosaic --help` and `rfd3-mosaic init --help` for common commands and
options; `--help-all` shows the complete reference. Advanced commands remain
available.

The [user workflow guide](WORKFLOW_GUIDE.md) covers generation lengths,
terminal extensions, multiple components, sequence/ligand conditioning and
motion controls. The [CLI reference](USER_CLI.md) retains the full advanced
workflow. For an explicitly supplied complete backbone, experimental
[`prepare-scaffold`](COMPLETE_SCAFFOLD.zh-CN.md) provides reference-conditioned
partial diffusion with locked or coupled mobile seeds; this is an optional
workflow with its own supported scope.

Public runs default to 50 timesteps. Set `sampling.timesteps` to an integer
from 2 to 200 to change the schedule. For example, this configuration uses
75 timesteps and keeps the seed in place.

```yaml
sampling:
  timesteps: 75
  enable_rigid_drag: false
```

The default `sampling.geometry_postprocess: check_only` restores hard constraints,
audits the result and exports it. Iterative C-alpha,
peptide and covalent repair has been removed; `geometry_postprocess: repair`
is rejected. See the [archive record](archive/iterative_geometry_repair/README.md).
Failed geometry remains flagged in output metadata; removing repair does not
turn failed checks into passes.
