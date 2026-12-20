# Preparing and tracking a batch of C3 tasks

Start with the [single-task tutorial](WORKED_EXAMPLE.md). This guide uses
the same C3 template and the default random initializer. Preparation runs
on CPU. Each invocation of `run` executes or submits **one prepared task**.

## Prepare three starts

Run from the checkout root. Use a fresh directory on a filesystem that
will remain accessible to the execution host.

```bash
rfd3-mosaic prepare-poses examples/rfd3_mosaic/hoyeung_contig_cn.yaml \
  --count 3 --seed 100 --list-commands --output-dir ./c3-batch
```

The bundled example produces `Prepared 3/3 Ho-Yeung pose tasks`.
`--list-commands` prints a suggestion for every staged task alongside
diagnostics. It does not execute the commands. Use the JSON record for
automation.

| Setting | Effect for this initializer |
| --- | --- |
| `--count` | Requested draws, 1–4,096 per batch. Omitting the option requests 1,000. |
| `--seed 100` | The placement seed for zero-based draw `i` is `100 + i`. |
| `sampling.seed: 42` in the template | The prepared diffusion seed is `42 + i`. |
| `sampling.designs` in each generated YAML | Preparation sets this to 1. A direct task with multiple designs reuses its initial placement. |

For a second batch, pick a new directory and avoid overlapping placement
seed ranges if you want new draws. Repeating the same template in a new
directory with a different `--seed` still reuses the template's diffusion
seed sequence.

## Check the preparation record

Read the recorded paths rather than assuming that every trial produced a
YAML file. This snippet only reads the batch.

```bash
python - <<'PY'
import json
from pathlib import Path

batch = json.loads(Path("c3-batch/pose_tasks.json").read_text())
ready = 0
for row in batch["attempts"]:
    if row["status"] == "staged":
        task = Path(row["task"])
        if not task.is_file():
            raise FileNotFoundError(task)
        ready += 1
        print(row["index"], row["pose_seed"], task)
    else:
        print(row["index"], row["status"], row.get("reason", ""))
print("Staged", ready, "of", batch["requested_count"])
PY
```

The last line should read `Staged 3 of 3` for this example. If any draw
fails, the initializer records the reason and exits with code 2 after
writing the batch summary. It does not replace failed draws. A command
syntax error can also return 2, so check the terminal and the record.

## Run one task

Inspect a staged YAML before committing GPU time. In the example the
first staged task has index 0.

```bash
task="$PWD/c3-batch/trial-0000/mosaic.yaml"
rfd3-mosaic plan "$task"
```

Choose **one** execution method for this task. On an allocated GPU host,
the local executor waits for completion.

```bash
rfd3-mosaic run "$task" --profile local --run-root "$PWD/runs"
```

For Slurm, configure a [site profile](INSTALLATION.md#run-on-slurm) first.
The following command submits one job and returns a receipt.

```bash
rfd3-mosaic run "$task" --profile "$PWD/my-cluster.yaml" --run-root "$PWD/runs"
```

## Track completion and retries

Save the path printed after `submission receipt` next to the task index.
Replace the path below with the actual receipt. Use `status` to check
progress and `report` after completion.

```bash
receipt="/path/to/submission.json"
rfd3-mosaic status "$receipt"
rfd3-mosaic report "$receipt"
```

For each remaining staged row, set `task` to its recorded path and repeat
the chosen execution method. Check existing receipts before resubmitting.
Keep the original YAML and receipt for each retry, and record the new
receipt separately. If the template or input changes, prepare a new batch.

Count draws, staged tasks, completed runs and generated structures
separately. A Slurm job ID confirms submission. The run report gives
the generated count and check results. See [troubleshooting](TROUBLESHOOTING.md)
for incomplete batches and missing outputs.
