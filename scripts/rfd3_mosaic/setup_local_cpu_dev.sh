#!/usr/bin/env bash
set -euo pipefail

REPOSITORY_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
VENV_PATH="$REPOSITORY_ROOT/.venv-local"
PYTHON_BIN=${MOSAIC_PYTHON:-python3.12}

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python 3.12 is required. Install it or set MOSAIC_PYTHON to its executable." >&2
  exit 1
fi
"$PYTHON_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else "Python 3.12 or later is required")'
PYTHON_BIN=$("$PYTHON_BIN" -c 'import sys; print(sys.executable)')

cd "$REPOSITORY_ROOT"
"$PYTHON_BIN" -m venv "$VENV_PATH"
"$VENV_PATH/bin/python" -m pip install \
  --require-hashes -r .github/requirements-pip-bootstrap.txt

# Install CPU torch first so resolving the editable project does not pull the
# much larger CUDA wheel set on a workstation without an NVIDIA device.
"$VENV_PATH/bin/python" -m pip install \
  'torch>=2.11.0' \
  --index-url https://download.pytorch.org/whl/cpu

"$VENV_PATH/bin/python" -m pip install \
  -e '.[rfd3]' \
  pytest \
  build \
  ruff==0.8.3

"$VENV_PATH/bin/python" -m pip check

DEBUG=false TYPE_CHECK=false NAN_CHECK=true \
  "$VENV_PATH/bin/python" - <<'PY'
import sys
import torch
import pydantic
import rfd3
import rfd3_mosaic

print("Local RFD3-Mosaic CPU environment ready")
print("python:", sys.version.split()[0])
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("pydantic:", pydantic.__version__)
PY

echo
echo "Activate with:"
echo "  source scripts/rfd3_mosaic/activate_local_dev.sh"
