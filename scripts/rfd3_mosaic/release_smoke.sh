#!/bin/bash
set -euo pipefail

REPOSITORY=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SMOKE_ROOT=$(mktemp -d)
trap 'rm -rf "$SMOKE_ROOT"' EXIT
if [[ -n "${PYTHON:-}" ]]; then
    PYTHON_BIN=$(command -v "$PYTHON" || true)
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    PYTHON_BIN="$VIRTUAL_ENV/bin/python"
elif [[ -x "$REPOSITORY/.venv-local/bin/python" ]]; then
    PYTHON_BIN="$REPOSITORY/.venv-local/bin/python"
else
    PYTHON_BIN=$(command -v python3 || command -v python || true)
fi
if [[ -z "$PYTHON_BIN" || ! -x "$PYTHON_BIN" ]]; then
    echo "No Python interpreter is available for the wheel smoke" >&2
    exit 1
fi
# Resolve relative interpreter paths before leaving the checkout.
PYTHON_BIN=$("$PYTHON_BIN" -c 'import sys; print(sys.executable)')

WHEEL=$("$PYTHON_BIN" - "$REPOSITORY/dist" <<'PY'
from pathlib import Path
import sys

wheels = (path for path in Path(sys.argv[1]).glob("rfd3_mosaic-*.whl") if path.is_file())
newest = max(wheels, key=lambda path: (path.stat().st_mtime_ns, path.name), default=None)
if newest is not None:
    print(newest)
PY
)
if [[ -z "$WHEEL" ]]; then
    echo "No RFD3-Mosaic wheel found below $REPOSITORY/dist" >&2
    exit 1
fi
WHEEL_BASENAME=$(basename "$WHEEL")
DIST_VERSION=${WHEEL_BASENAME%-py3-none-any.whl}
SDIST="$REPOSITORY/dist/$DIST_VERSION.tar.gz"
if [[ ! -f "$SDIST" ]]; then
    echo "No RFD3-Mosaic source distribution found below $REPOSITORY/dist" >&2
    exit 1
fi
if tar -tzf "$SDIST" | grep -E \
    '/(configs/rfd3_mosaic/sites|docs/internal|experiments|reports|scripts)/' \
    >/dev/null; then
    echo "Source distribution contains internal deployment material" >&2
    exit 1
fi
# Use the selected interpreter's standard installer when it is available.
# GitHub-hosted runners provide ``pip`` with setup-python but do not promise
# the optional ``uv`` executable.  Local Mosaic development environments are
# intentionally allowed to be uv-created, pip-less environments, so retain a
# guarded uv fallback instead of requiring either installer everywhere.
if "$PYTHON_BIN" -m pip --version >/dev/null 2>&1; then
    "$PYTHON_BIN" -m pip install \
        --disable-pip-version-check \
        --no-deps \
        --target "$SMOKE_ROOT/site-packages" \
        "$WHEEL"
elif command -v uv >/dev/null 2>&1; then
    uv pip install --no-deps --target "$SMOKE_ROOT/site-packages" "$WHEEL"
else
    echo "Wheel smoke requires pip for $PYTHON_BIN or the uv executable" >&2
    exit 1
fi

PROFILE_ROOT="$SMOKE_ROOT/site-packages/rfd3_mosaic/resources/configs/rfd3_mosaic/execution"
test -f "$PROFILE_ROOT/local.yaml"
test -f "$PROFILE_ROOT/slurm-example.yaml"
for private_profile in v100.yaml p100.yaml a100_80g.yaml h100.yaml; do
    test ! -e "$PROFILE_ROOT/$private_profile"
done
if grep -R -l -i -E '/dss/|dssfs|/scratch/[a-z]/|pn[0-9]{2}[a-z]{2}|re[0-9]{2}[a-z]{3}[0-9]|/(home|Users)/[a-z0-9_.-]+|login\.ai\.lrz' \
    "$SMOKE_ROOT/site-packages/rfd3_mosaic" >/dev/null; then
    echo "Wheel contains a private deployment path" >&2
    exit 1
fi

# Check the installed examples against the release manifest outside the checkout.
"$PYTHON_BIN" - "$REPOSITORY" "$SMOKE_ROOT/site-packages" <<'PYTHON'
import sys
import tomllib
from pathlib import Path

source, installed = map(Path, sys.argv[1:])
config = tomllib.loads((source / "pyproject.toml").read_text(encoding="utf-8"))
files = config["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
root = "rfd3_mosaic/resources/examples/rfd3_mosaic/"
expected = {dest for dest in files.values() if dest.startswith(root)}
actual = {
    path.relative_to(installed).as_posix()
    for path in (installed / root).rglob("*")
    if path.is_file()
}
if not expected or actual != expected:
    raise SystemExit(f"Unexpected wheel example inventory: {actual ^ expected}")
for path in (source / "examples/rfd3_mosaic").glob("*.yaml"):
    if root + path.name not in actual:
        raise SystemExit(f"Missing example in wheel: {path.name}")
PYTHON

# A placeholder checks path resolution only; this smoke never loads weights.
printf 'release-smoke-checkpoint\n' > "$SMOKE_ROOT/rfd3_latest.ckpt"
printf 'data_release_smoke\n' > "$SMOKE_ROOT/source.cif"
cat > "$SMOKE_ROOT/template.json" <<'EOF'
{"release-smoke": {"input": "source.cif", "symmetry": {"id": "C3"}}}
EOF
cat > "$SMOKE_ROOT/local-profile.yaml" <<EOF
schema_version: 1
name: local-release-smoke
executor: local
setup_commands: []
checkpoint: $SMOKE_ROOT/rfd3_latest.ckpt
foundry_checkpoint_dirs: $SMOKE_ROOT
EOF
cat > "$SMOKE_ROOT/experiment.yaml" <<EOF
schema_version: 1
name: installed-release-smoke
topology:
  kind: central_motif
  template_input: $SMOKE_ROOT/template.json
  fixed_selector: A1
resources:
  profile: $SMOKE_ROOT/local-profile.yaml
output:
  root: $SMOKE_ROOT/runs
  campaign: release-smoke
EOF
cd "$SMOKE_ROOT"
PYTHONPATH="$SMOKE_ROOT/site-packages" "$PYTHON_BIN" -m rfd3_mosaic.cli \
    capabilities --format json >/dev/null
PYTHONPATH="$SMOKE_ROOT/site-packages" "$PYTHON_BIN" -m rfd3_mosaic.cli doctor \
    --profile local \
    --checkpoint "$SMOKE_ROOT/rfd3_latest.ckpt" \
    --format json >/dev/null
PYTHONPATH="$SMOKE_ROOT/site-packages" "$PYTHON_BIN" -m rfd3_mosaic.cli \
    examples --format json >/dev/null
PYTHONPATH="$SMOKE_ROOT/site-packages" "$PYTHON_BIN" -m rfd3_mosaic.cli \
    examples --copy random-cn --output "$SMOKE_ROOT/random-cn.yaml" >/dev/null
PYTHONPATH="$SMOKE_ROOT/site-packages" "$PYTHON_BIN" -m rfd3_mosaic.cli \
    plan "$SMOKE_ROOT/random-cn.yaml" > "$SMOKE_ROOT/example-plan.txt"
grep -q 'assembly lowering: ready' "$SMOKE_ROOT/example-plan.txt"
PYTHONPATH="$SMOKE_ROOT/site-packages" "$PYTHON_BIN" -m rfd3_mosaic.cli \
    examples --copy central-motif \
    --output "$SMOKE_ROOT/example.yaml" >/dev/null
PYTHONPATH="$SMOKE_ROOT/site-packages" "$PYTHON_BIN" -m rfd3_mosaic.cli \
    examples --copy supplied-interface-oligomer \
    --output "$SMOKE_ROOT/interface-oligomer.yaml" >/dev/null
PYTHONPATH="$SMOKE_ROOT/site-packages" "$PYTHON_BIN" -m rfd3_mosaic.cli \
    profiles --format json >/dev/null
PYTHONPATH="$SMOKE_ROOT/site-packages" "$PYTHON_BIN" -m rfd3_mosaic.cli \
    profiles --copy-slurm "$SMOKE_ROOT/slurm.yaml" >/dev/null
PYTHONPATH="$SMOKE_ROOT/site-packages" "$PYTHON_BIN" -m rfd3_mosaic.cli init \
    "$SMOKE_ROOT/design.yaml" \
    --task central-motif \
    --input "$SMOKE_ROOT/source.cif" \
    --motif-selector A1 \
    --designs 3 \
    --pose-radius-minimum 12 \
    --pose-radius-maximum 18 \
    --pose-orientation uniform_so3 \
    --pose-seed 100 >/dev/null
PYTHONPATH="$SMOKE_ROOT/site-packages" "$PYTHON_BIN" -m rfd3_mosaic.cli render \
    "$SMOKE_ROOT/experiment.yaml" \
    --output-dir "$SMOKE_ROOT/rendered" >/dev/null
test ! -e "$SMOKE_ROOT/rendered/source_snapshot.tar.gz"
grep -q 'python -m rfd3_mosaic.experiment_worker' \
    "$SMOKE_ROOT/rendered/generated_job.sbatch"
echo "RFD3-Mosaic wheel smoke: PASSED"
