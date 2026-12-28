# RFD3-Mosaic

RFD3-Mosaic extends RFdiffusion3 to generate symmetric protein backbones
around a supplied interface. It supports cyclic assemblies and experimental
dihedral assemblies. The input specifies the interface fragments, symmetry
and linker lengths. Initial placements may be supplied or sampled.

This is a **research preview**. Full-copy C3 with rigid drag is the recommended
starting workflow; Pruned is retained for controlled comparisons. CPU preparation
does not require weights. Backbone generation requires a compatible NVIDIA GPU
and an RFdiffusion3 checkpoint. See the [validation scope](DEVELOPMENT_STATUS.md)
before extending a tested configuration to other inputs or symmetry groups.

[Installation](#getting-started) · [C3 example](#first-c3-example) · [Inputs](#design-workflows) · [Sampling](#configure-sampling) · [Methods](#how-mosaic-works) · [Outputs](#outputs-and-interpretation) · [Documentation](docs/rfd3_mosaic/README.md)

## Getting started

[Install from scratch](docs/rfd3_mosaic/INSTALLATION.md) · [Worked C3 example](docs/rfd3_mosaic/WORKED_EXAMPLE.md) · [Batch runs](docs/rfd3_mosaic/BATCH_RUNS.md) · [Troubleshooting](docs/rfd3_mosaic/TROUBLESHOOTING.md)

Clone the Mosaic integration branch explicitly. The repository's default
branch does not contain this preview. The public checkout is shown below;
the [installation guide](docs/rfd3_mosaic/INSTALLATION.md) also covers the
laboratory repository, which requires access permission.

```bash
git clone --single-branch --branch integration/mosaic-foundry-20261222 \
  https://github.com/zhaohaixi2005-a11y/rfd3-mosaic.git rfd3-mosaic
cd rfd3-mosaic
git rev-parse HEAD
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r .github/requirements-pip-bootstrap.txt
# Install the appropriate CPU or CUDA PyTorch build before the next command.
python -m pip install -e ".[rfd3]"
python -m pip check
```

Use the [PyTorch installation instructions](https://pytorch.org/get-started/locally/)
for the execution host. Python 3.12 is the validated environment; preparation
can run on CPU, while inference needs CUDA. Record the commit printed above
with each experiment. Keep the checkout in place for the editable installation.

For inference, place an authorized RFdiffusion3 checkpoint at
`~/.foundry/checkpoints/rfd3_latest.ckpt` or set its path in an execution
profile. Check the environment with `rfd3-mosaic doctor --profile local`.
See [installation and Slurm profiles](docs/rfd3_mosaic/INSTALLATION.md).

### First C3 example

From the repository root, prepare one random starting pose on CPU in a new
directory. The [LHD101 template](examples/rfd3_mosaic/hoyeung_contig_cn.yaml)
uses the interface supplied with the checkout.

```bash
rfd3-mosaic prepare-poses examples/rfd3_mosaic/hoyeung_contig_cn.yaml \
  --count 1 --seed 0 --output-dir ./c3-poses
rfd3-mosaic plan ./c3-poses/trial-0000/mosaic.yaml
rfd3-mosaic validate ./c3-poses/trial-0000/mosaic.yaml
```

Preparation stops after writing the task. Check the backend in the preparation
output and the drag setting in the plan. Run the prepared task on a GPU host.
Replace `RECEIPT_PATH` with the `submission.json` path printed by `run`.

```bash
rfd3-mosaic run ./c3-poses/trial-0000/mosaic.yaml --run-root ./runs
rfd3-mosaic report RECEIPT_PATH
```

## Design workflows

The [example index](examples/rfd3_mosaic/README.md) separates random starts,
direct tasks and additional references. Run `rfd3-mosaic examples` to list
the templates available from the installed CLI. Use `rfd3-mosaic examples
--copy random-cn --output start.yaml` to create an editable copy with the
input path resolved.

| Input | Configuration |
| --- | --- |
| A two-chain interface and random cyclic poses | Copy the [Cn template](examples/rfd3_mosaic/hoyeung_contig_cn.yaml). Set `input`, `symmetry` and `contig`. The [contig guide](docs/rfd3_mosaic/HOYEUNG_CONTIG_INPUT.md) covers residue IDs and chain order for Cn with n ≥ 3. |
| A dihedral assembly | Use the [experimental Dn guide](docs/rfd3_mosaic/EXPERIMENTAL_DIHEDRAL.md) and explicit fragment connections. D2 and D3 have four and six chains. Check whether the two cyclic components contact each other. |
| An existing placement or a single motif | Follow [init → run → report](docs/rfd3_mosaic/QUICKSTART.md). Direct runs keep the task's own settings. |

In the C₃ example, `Y211-241/70-100/X165-194` specifies chain B residues
211–241, a generated linker of 70–100 residues, then chain A residues
165–194 from a neighboring copy. The template uses Y for B and X for A.
For a [discontinuous motif](examples/rfd3_mosaic/discontinuous_contig_cn.yaml),
list the fixed ranges on each side in sequence order and specify a linker
between each successive pair.

## Configure sampling

For both Cn and experimental Dn, `prepare-poses` makes **1,000 random draws**
by default. Use `--count` to request 1–4,096 draws. Each successful draw produces one
task with `sampling.designs: 1`. To generate multiple samples from the same
placement, change `sampling.designs` in the prepared task.

`prepare-poses` records all attempts in `pose_tasks.json` and prints the first
runnable command. Use `--list-commands` to display all runnable commands.
Preparation stops before inference.

Edit the template's `sampling` section before preparing poses. These are the
selected defaults for standard-memory C3 random starts with a compatible rigid
interface. Other symmetry groups retain their existing network defaults.

```yaml
sampling:
  timesteps: 50
  enable_rigid_drag: true
  execution_backend: explicit_all_copy
  representative_hidden_policy: independent
  low_memory_mode: false
  mosaic_denoiser_backend: padded
  mosaic_network_precision: bf16-mixed
  cache_static_atom_pair_bias: false
  drag_schedule: early_stop
  drag_pair_pooling: full
  drag_transport: none
```

- **Schedule** — `timesteps` accepts integers from 2 to 200. The illustrated
  50 noise levels give 49 denoising steps.
- **Seed movement** — Rigid drag translates both interface fragments together
  during diffusion. To keep their initial placement fixed in a prepared task,
  set `enable_rigid_drag: false` and `drag_schedule: constant`; keep
  `drag_pair_pooling: full` and `drag_transport: none`. Low-memory inference
  also requires the legacy network; see the [configuration switches](docs/rfd3_mosaic/PADDED_INFERENCE.md#switch-an-existing-task).
- **Decoder pruning (comparison)** — Set `execution_backend: representative_monomer` and
  `representative_hidden_policy: decoder_dependencies` together. Both Mosaic
  backends support rigid drag.

Both modes keep geometry in FP32. The selected early-stop schedule applies
24 drag updates over 49 denoising steps. See [padded inference and C3 defaults](docs/rfd3_mosaic/PADDED_INFERENCE.md)
for scope, precision, trajectory recording and historical settings.

## How Mosaic works

With drag enabled, Mosaic updates the conditioning seed target before denoising
and restores the interface at that updated position. Early stopping freezes
this target for the remaining steps; denoising and symmetry projection continue.
The initial random draw is independent of the drag schedule.

| Method | How each step uses the chains |
| --- | --- |
| Native RFD3 · reference | Uses the upstream denoiser and configured native symmetry schedule. It does not use Mosaic rigid drag. |
| Mosaic full-copy · default | Decodes every chain, maps their predictions into one reference frame, averages corresponding coordinates and expands the result by symmetry. |
| Mosaic decoder-pruned · comparison | Keeps full-chain context. In the padded path, earlier atom-decoder blocks compute all rows; the final block computes representative query rows using full-assembly keys and values. Mosaic expands the representative coordinates after each recycle. |

Both Mosaic variants use the same selected C3 drag schedule. Pruning changes
decoder computation, not the drag protocol, and does not establish a speed or
quality advantage. See [backend details](docs/rfd3_mosaic/REPRESENTATIVE_MONOMER.md)
for the distinction between padded and legacy execution.

### Historical method illustrations

The illustrations below describe the earlier **fixed-seed, legacy** workflow.
They explain orbit averaging and decoder dependencies, but do not depict the
current padded Pruned implementation or early-stop drag. Point clouds and final
structures are schematic, not a comparison of measured design quality.

<details>
<summary><strong>C3 overview</strong> · Historical fixed-seed workflow</summary>

[![Historical fixed-seed C3 sampling overview.](docs/rfd3_mosaic/assets/c3-overview.png)](docs/rfd3_mosaic/assets/c3-overview.png)

</details>

<details>
<summary><strong>Native RFD3</strong> · Scheduled symmetry</summary>

[![Native C3 sampling with Gaussian noise, joint denoising, scheduled symmetry expansion and an Euler update.](docs/rfd3_mosaic/assets/c3-native.png)](docs/rfd3_mosaic/assets/c3-native.png)

</details>

<details>
<summary><strong>Mosaic full-copy</strong> · Orbit averaging</summary>

[![Full-copy C3 sampling with coupled noise, all-chain decoding, orbit averaging and a projected Euler step.](docs/rfd3_mosaic/assets/c3-full-copy.png)](docs/rfd3_mosaic/assets/c3-full-copy.png)

</details>

<details>
<summary><strong>Mosaic decoder-pruned</strong> · Dependencies across chains</summary>

[![The C3 atom decoder traces dependencies from chain A, computes retained rows and expands the representative coordinates.](docs/rfd3_mosaic/assets/c3-decoder-pruned.png)](docs/rfd3_mosaic/assets/c3-decoder-pruned.png)

</details>

## Outputs and interpretation

Each run stores the generated structures in `generated_structures_cif/`
alongside the input records, resolved settings and structural audits.

**Check the seed–linker junctions**, especially with rigid drag. A seed can
retain its internal geometry while the adjacent backbone has unusual Cα
spacing or peptide C–N distances. Review clashes, chain continuity, symmetry
and connectivity before selecting backbones. Geometry checks flag issues
without repairing coordinates. Sequence design and refolding are separate steps.

## Documentation and attribution

**Users** · [Workflow guide](docs/rfd3_mosaic/WORKFLOW_GUIDE.md) · [CLI reference](docs/rfd3_mosaic/USER_CLI.md) · [Metric definitions](docs/rfd3_mosaic/STRUCTURE_METRIC_PROVENANCE.md)

**Developers** · [Contributing](CONTRIBUTING.md) · [Validation scope](DEVELOPMENT_STATUS.md) · [Security](SECURITY.md)

RFD3-Mosaic is a research extension of [Foundry](https://github.com/RosettaCommons/foundry)
and [RFdiffusion3](models/rfd3/README.md). The random initializer adapts
[Ho Yeung Chim's interface-seed workflow](docs/rfd3_mosaic/HO_YEUNG_LHD101_C3.md).
See the [initializer notice](docs/rfd3_mosaic/HO_YEUNG_INITIALIZER_BSD_NOTICE.txt)
and [BSD 3-Clause license](LICENSE.md). Please cite the upstream methods and
models used in your work.
