# Troubleshooting RFD3-Mosaic

Use the [bundled C3 example](WORKED_EXAMPLE.md) to isolate installation
problems from changes to your own input. Start at the first command that
failed. Keep the original task and any submission receipt.

## Installation and access

| Symptom | What to check |
| --- | --- |
| Git reports a missing repository or branch | Verify repository access and use the [matching repository and branch](INSTALLATION.md). Check `git branch --show-current` in an existing checkout. |
| The example file is missing | Run `git rev-parse --show-toplevel` and change to that directory. Confirm that `examples/rfd3_mosaic/hoyeung_contig_cn.yaml` exists. |
| `rfd3-mosaic: command not found` | Activate the checkout's environment with `source .venv/bin/activate`. Check `command -v python` and `python -m pip show rfd3-mosaic`. |
| `ModuleNotFoundError` during validation | Run `python -m pip check` in the active environment. From the checkout root, install `python -m pip install -e ".[rfd3]"` with its dependencies. Planning alone exercises only part of the runtime. |

**Mirror warnings during validation.** AtomWorks may warn about missing
`CCD_MIRROR_PATH` or `PDB_MIRROR_PATH`. The bundled example reads a local
PDB. Check the final geometry and RFD3 input lines in
[CPU validation](WORKED_EXAMPLE.md#validate-the-input-on-cpu) to see
whether this task passed.

## GPU and checkpoint diagnostics

Run `rfd3-mosaic doctor --profile local` on the host where inference will
run. For a custom profile, pass its absolute YAML path instead of `local`.

- **`PASS torch` with `cuda=False`.** CPU preparation can proceed. For GPU
  execution, confirm that the process has a GPU allocation and the active
  environment contains a CUDA build of PyTorch. Recheck from the compute node.
- **`FAIL checkpoint`.** Inspect the reported path. The local profile expects
  a nonempty `~/.foundry/checkpoints/rfd3_latest.ckpt`. Follow the
  [checkpoint instructions](INSTALLATION.md) for a shared or missing file.
- **CUDA out of memory.** Check available memory and other workloads on
  the allocated GPU. If you need the same drag settings, use a device with
  sufficient memory. Low-memory mode requires fixed placement. If that change
  is acceptable, set `sampling.enable_rigid_drag` to `false` and
  `sampling.low_memory_mode` to `true` in a copy of the template, then prepare
  a fresh batch. Record the changed settings with your results.

## Input and preparation

**The input path fails after copying the YAML.** Resolve `input` relative
to the template directory. Keep the original relative layout or use an
absolute path accessible from the execution host. A staged YAML also refers
to its copied structure by absolute path. Prepare a new batch at its final
location if the original path is no longer available.

**A selector or contig is rejected.** Check both chain identifiers and
residue numbers against the supplied structure. In the
[Cn shorthand](HOYEUNG_CONTIG_INPUT.md), `X` maps to A and `Y` maps to B.
Use one string, change chains exactly once and keep ranges on each side
non-overlapping. Give a positive linker length or range between every pair
of consecutive fragments. Omit explicit `generation` and `constraints`.

**The output directory already exists.** Choose a new `--output-dir`.
The random initializer creates the directory itself. Keep the previous
directory intact while any job refers to its files.

**The staged count is smaller than requested.** Read the failed rows in
[the batch record](BATCH_RUNS.md#check-the-preparation-record). If
`pose_tasks.json` is missing after an interruption, `attempts.jsonl` may
still contain completed draws. Check the original error before retrying.

## Execution and results

| Symptom | Next step |
| --- | --- |
| Preparation succeeded but there are no structures | `prepare-poses` writes task files. `plan` describes one task. Use [one execution method](BATCH_RUNS.md#run-one-task) to start inference. |
| Slurm returned a job ID but the run directory is empty | Check `rfd3-mosaic status` with the receipt path. For a failed job, inspect scheduler logs, environment activation and shared paths before retrying. |
| The run finished but the CIF is hard to locate | Pass the receipt to `rfd3-mosaic report`. Find `expected_run_directory` in the receipt and inspect `generated_structures_cif/` under that directory. |
| A generated CIF carries warnings | Read the [reported checks](../../README.md#outputs-and-interpretation). Generation and individual geometry checks have separate outcomes. |

When reporting a problem, include the commit, Python version, failing
command, first relevant error and redacted diagnostics. Remove credentials,
private paths, account names and unpublished inputs before sharing.
