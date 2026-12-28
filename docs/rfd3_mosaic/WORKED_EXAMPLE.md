# First C3 task with the bundled LHD101 interface

Start in the repository root with the [Mosaic environment](INSTALLATION.md)
active. Preparation, planning and validation run on CPU without weights.
Stop after validation to check your installation without starting inference.

## Prepare one task

The [example YAML](../../examples/rfd3_mosaic/hoyeung_contig_cn.yaml) reads
[7mwr_interface.pdb](../../examples/rfd3_mosaic/lhd101_c3/inputs/7mwr_interface.pdb)
relative to the YAML file. These are the relevant fields from the example.

```yaml
input: lhd101_c3/inputs/7mwr_interface.pdb
symmetry: C3
contig: Y211-241/70-100/X165-194
```

The order is B211–241 (`Y`), a linker of 70–100 residues, then A165–194
(`X`) from a neighboring copy. The example already contains both fragments.
Use the complete file in the command below. Choose a fresh output directory
and let Mosaic create it.

```bash
rfd3-mosaic prepare-poses examples/rfd3_mosaic/hoyeung_contig_cn.yaml \
  --count 1 --seed 0 --output-dir ./c3-poses
```

The first two lines for this example are

```text
Prepared 1/1 Ho-Yeung pose tasks
Drag enabled. Backend explicit_all_copy.
```

The CLI also prints a suggested run command and the path to the preparation
record. At this point no inference has taken place.

```text
c3-poses/
├── 7mwr_interface.pdb
├── attempts.jsonl
├── pose_tasks.json
└── trial-0000/
    ├── expected_pre_model_seed.npy
    └── mosaic.yaml
```

`pose_tasks.json` lists the draws and task paths. `attempts.jsonl` records
each attempt as it finishes. The NumPy file stores the expected seed
coordinates before inference. Keep the batch directory in place because
the prepared YAML references the copied input by absolute path.

## Inspect the plan

```bash
rfd3-mosaic plan ./c3-poses/trial-0000/mosaic.yaml
```

Selected lines from the CPU example follow.

```text
symmetry:   C3
task:       preserve supplied interface geometry
designs:    1 (one shared initial pose)
memory:     standard
network:    padded / bf16-mixed
Rigid drag: early_stop; pooling=full; transport=none.
pair cache: off
```

In this draw, the linker length resolves to 100 residues. The placement
seed is 0 and the diffusion seed in the prepared YAML is 42. The plan
summarizes the task. It skips the RFD3 runtime preflight and model loading.

## Validate the input on CPU

```bash
rfd3-mosaic validate ./c3-poses/trial-0000/mosaic.yaml
```

With the bundled template and the seeds above, the final checks include
these lines.

```text
geometry:    PASSED (2988 atoms, 483 residues, 3 protein chains)
RFD3 input:  PASSED (native sampler compatibility and complete CPU feature pipeline)
configuration: shipped_source_configuration
checkpoint/model forward: not validated
```

This checks the compiled input and CPU features. The counts describe the
input to the model. The last line is expected before loading weights.

## Run on a GPU

After [checkpoint setup](INSTALLATION.md), check the environment on the
allocated GPU host. The following command runs one task synchronously.
The explicit output root keeps runs outside the example directory.

```bash
rfd3-mosaic doctor --profile local
rfd3-mosaic run ./c3-poses/trial-0000/mosaic.yaml \
  --profile local --run-root "$PWD/runs"
```

## Read the report

A successful local run prints `Completed local run` and a `submission receipt`
path. Replace the value below with that exact path, including `submission.json`.

```bash
receipt="/path/to/submission.json"
rfd3-mosaic report "$receipt"
python -c 'import json, sys; print(json.load(open(sys.argv[1]))["expected_run_directory"])' "$receipt"
```

Use the printed run directory to locate the expected artifacts.

| Path within the run | Contents |
| --- | --- |
| `input/presymmetrized_input.cif` | Compiled input for this single pose |
| `*_model_0.cif.gz` | Raw model output |
| `generated_structures_cif/` | Plain CIF files for inspection |

Check the generated count and review the reported geometry checks separately.
A retained CIF can carry warnings. See [output interpretation](../../README.md#outputs-and-interpretation)
and [troubleshooting](TROUBLESHOOTING.md).

To prepare multiple independent starts, continue with [batch runs](BATCH_RUNS.md).
For an existing placement, follow the [supplied-pose quick start](QUICKSTART.md).
