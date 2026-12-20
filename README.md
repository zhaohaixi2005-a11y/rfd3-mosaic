# RFD3-Mosaic

RFD3-Mosaic builds symmetric protein backbones around a supplied interface.
Start with two fragments from a protein complex, choose the symmetry and
linker length, then sample initial placements or use a pose you already have.

[First run](#getting-started) · [Use your own input](#design-workflows) · [Settings](#configure-sampling) · [Methods](#how-mosaic-works) · [Results](#outputs-and-interpretation) · [All guides](docs/rfd3_mosaic/README.md)

[![C3 sampling overview. Native RFD3 uses scheduled symmetry. Mosaic uses orbit-coupled noise with full-copy averaging or a pruned atom decoder.](docs/rfd3_mosaic/assets/c3-overview.png)](docs/rfd3_mosaic/assets/c3-overview.png)

*Three ways to sample the same C₃ interface. The colors identify chains A, B
and C. The point clouds illustrate intermediate states. Open any figure at
full resolution to read the equations.*

## Getting started

Use Python 3.12 and a checkout of this branch. Create a virtual environment
and install PyTorch for your CUDA runtime before installing Mosaic.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install the PyTorch build for your machine here.
python -m pip install -e ".[rfd3]"
```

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
```

Preparation stops after writing the task. Check the backend and drag setting
in the plan. On a machine with a compatible GPU, run the prepared task.
Replace `RUN_DIRECTORY` with the path printed by `run` once it finishes.

```bash
rfd3-mosaic run ./c3-poses/trial-0000/mosaic.yaml --run-root ./runs
rfd3-mosaic report RUN_DIRECTORY
```

## Design workflows

Choose one of the following starting points. The examples in
[examples/rfd3_mosaic](examples/rfd3_mosaic/) use portable settings.
The developer validation files are separate.

| Starting point | What to change |
| --- | --- |
| A two-fragment interface and random cyclic poses | Copy the [Cn template](examples/rfd3_mosaic/hoyeung_contig_cn.yaml). Set `input`, `symmetry` and `contig`. The [contig guide](docs/rfd3_mosaic/HOYEUNG_CONTIG_INPUT.md) covers residue IDs and chain order for Cn with n ≥ 3. |
| A dihedral assembly | Use the [experimental Dn guide](docs/rfd3_mosaic/EXPERIMENTAL_DIHEDRAL.md) and explicit fragment connections. D2 and D3 have four and six chains. Check whether the two cyclic components contact each other. |
| An existing placement or a single motif | Follow [init → run → report](docs/rfd3_mosaic/QUICKSTART.md). Direct runs keep the task's own settings. |

In the C₃ example, `Y211-241/70-100/X165-194` specifies chain B residues
211–241, a generated linker of 70–100 residues, then chain A residues
165–194 from a neighboring copy. The template uses Y for B and X for A.

## Configure sampling

**Starting poses and diffusion samples are separate controls.** Set `--count`
to draw 1–4,096 initial poses. The default is 1,000 for Cn and 4 for
experimental Dn. Each successful draw produces one task. Preparation records
all attempts in `pose_tasks.json` and prints the first runnable command.
Use `--list-commands` to print the entire list.
Set `sampling.designs` in a prepared task to sample that placement more than once.

Edit the template's `sampling` section before preparing poses. These are the
defaults for standard-memory random starts with a compatible rigid interface.

```yaml
sampling:
  timesteps: 50
  enable_rigid_drag: true
  execution_backend: explicit_all_copy
  representative_hidden_policy: independent
  low_memory_mode: false
  cache_static_atom_pair_bias: true
```

- **Schedule** — `timesteps` accepts integers from 2 to 200. The illustrated
  50 noise levels give 49 denoising steps.
- **Seed movement** — Rigid drag translates both interface fragments together
  during diffusion. Set `enable_rigid_drag: false` to keep their initial
  placement fixed. Use this setting for low-memory inference.
- **Decoder pruning** — Set `execution_backend: representative_monomer` and
  `representative_hidden_policy: decoder_dependencies` together. Both Mosaic
  backends support rigid drag.

## How Mosaic works

The diagrams show the **fixed-seed** case. With drag enabled, Mosaic updates
the seed target before denoising and restores the interface at that updated
position. The initial random draw is independent of this setting.

| Method | How each step uses the chains |
| --- | --- |
| Native RFD3 · reference | Jointly denoises the chains. In the illustrated schedule, it expands one asymmetric unit for steps 1–44 and keeps the three predictions for steps 45–49. |
| Mosaic full-copy · default | Decodes every chain, maps their predictions into one reference frame, averages corresponding coordinates and expands the result by symmetry. |
| Mosaic decoder-pruned · optional | Keeps all chains in the encoder and token transformer. The atom decoder computes the rows needed for chain A, including dependencies on its neighbors. Mosaic expands that prediction to the assembly. |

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

Open `generated_structures_cif/` in the run directory for the generated
structures. The run also records the inputs, settings and structural audits.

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
