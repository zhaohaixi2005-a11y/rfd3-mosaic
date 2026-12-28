# Installing RFD3-Mosaic

The [C3 tutorial](WORKED_EXAMPLE.md) has two stopping points. You can prepare
and inspect a task on CPU without model weights. Generating a backbone also
requires a CUDA-capable GPU and the RFdiffusion3 checkpoint. The commands
below use Bash, Git and Python 3.12.

This branch integrates Foundry 1.0. Native RFD3 uses the upstream `fast`
preset by default. Compatible C3 rigid-drag jobs use a padded BF16 denoiser
inside Mosaic's FP32 constraint sampler, for both full-copy and Pruned.
Other Mosaic jobs retain the legacy path unless configured otherwise.
See [padded inference](PADDED_INFERENCE.md) for supported settings and precision
details. Both paths use the same Foundry installation.

## 1. Get the Mosaic branch

Choose **one** checkout. Both integration branches include the CLI, examples
and input files used in this guide. The laboratory repository is private and
requires repository access; laboratory membership alone does not grant access.

```bash
git clone --single-branch --branch integration/mosaic-foundry-20261222 \
  https://github.com/Khmelinskaia-Lab/foundry.git rfd3-mosaic
```

The public project mirror can be cloned without laboratory repository access.

```bash
git clone --single-branch --branch integration/mosaic-foundry-20261222 \
  https://github.com/zhaohaixi2005-a11y/rfd3-mosaic.git rfd3-mosaic
```

After either clone, enter the checkout and record the revision.

```bash
cd rfd3-mosaic
git branch --show-current
git rev-parse HEAD
```

Select the integration branch explicitly: the default branches of these
repositories are not the Mosaic preview. There is no stable release tag for
this preview; record the commit hash with each run. If you already have the
branch, start at its root. Keep the checkout in place while using an editable
install.

## 2. Install from the current checkout

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r .github/requirements-pip-bootstrap.txt
```

This branch integrates [Foundry 1.0.0](https://github.com/RosettaCommons/foundry/commit/9bb95da2defaf4c690d18b5e710d59fb17ae1f1b).
Use a fresh environment when upgrading from AtomWorks 2. Mosaic requires
PyTorch 2.11 or later and AtomWorks 3.0.2 or later in the 3.0 series.
The Mosaic distribution includes the Foundry model packages. Installing
`rc-foundry` alongside it can shadow those modules.

Use the [PyTorch installation selector](https://pytorch.org/get-started/locally/)
for your operating system and Pip. Choose CPU for preparation only or a CUDA
build compatible with the GPU host. Run the suggested command in the active
environment, then install Mosaic from this directory.

```bash
python -m pip install -e ".[rfd3]"
python -m pip check
command -v rfd3-mosaic
rfd3-mosaic capabilities
```

The executable should resolve inside `.venv/bin/`. In a new shell, return
to the repository root and run `source .venv/bin/activate` again. You can
now [prepare the example on CPU](WORKED_EXAMPLE.md#prepare-one-task).

Python 3.12 is the tested Python version. CPU validation has been exercised on
macOS; model inference is evaluated on Linux with NVIDIA CUDA. An import or
package installation on another platform is not an inference validation.

## 3. Configure the checkpoint for inference

Mosaic distributes the code separately from the model weights. If you have
access to the weights and need a local copy, use the bundled
[Foundry installer](../../src/foundry_cli/download_checkpoints.py).

```bash
foundry install rfd3 --checkpoint-dir "$HOME/.foundry/checkpoints"
test -s "$HOME/.foundry/checkpoints/rfd3_latest.ckpt"
```

If your group already provides the checkpoint, skip the download. Copy the
[local profile](../../configs/rfd3_mosaic/execution/local.yaml) to a personal
YAML file. Set `checkpoint` to the absolute path of the file and
`foundry_checkpoint_dirs` to its directory. Use the same `--profile` path
for diagnostics and execution.

## 4. Verify the installation

On the GPU host or in a GPU allocation, check the active environment.

```bash
rfd3-mosaic doctor --profile local
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

Check for `cuda=True` in the Torch diagnostic. An import can succeed with
`cuda=False`. The checkpoint check verifies that the file exists and has
content. Only inference tests model loading. Continue with the
[worked example](WORKED_EXAMPLE.md) or see [troubleshooting](TROUBLESHOOTING.md).

## Run on Slurm

The `local` profile runs directly on the current host. To submit through
Slurm, copy the [example profile](../../configs/rfd3_mosaic/execution/slurm-example.yaml)
and edit the copy for your site.

```bash
cp configs/rfd3_mosaic/execution/slurm-example.yaml my-cluster.yaml
```

Set the partition, GPU request, wall time and checkpoint paths. Configure
`setup_commands` to activate the environment on the compute node. Use
paths accessible to both submission and compute nodes. Keep site settings
out of version control.

```bash
rfd3-mosaic doctor --profile "$PWD/my-cluster.yaml"
```

The submission host may lack a GPU. Check CUDA separately on a compute
node. See [batch execution](BATCH_RUNS.md#run-one-task) for submission
and tracking.

## Build and test a release

For development, install `python -m pip install -e ".[rfd3,dev]"`.

```bash
make local-test
make mosaic-release-smoke
```

The release smoke uses the active virtual environment's Python, builds a wheel
and source archive, and installs the wheel into a temporary directory. It runs
outside the checkout using the selected environment's dependencies. It verifies
the CLI, bundled resources and job rendering with a placeholder checkpoint;
it does not load a model or create a fresh dependency environment.

If no environment is active, Make uses `.venv-local/bin/python`. To select a
different interpreter explicitly, pass `LOCAL_PYTHON=/absolute/path/to/python`.
The build frontend is included in the `dev` extra; `uv` is not required.
For the full CPU regression command, see [contributing](../../CONTRIBUTING.md#validation).
