#!/bin/bash
# Set up the checkout in place. Nothing goes into the system Python.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -s)" != Darwin ]]; then
  echo "This installer is for macOS." >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  python3.14 -m venv .venv
fi
export PYTHONNOUSERSITE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export DIVA_DATA="$PWD/.local/setup"
py="$PWD/.venv/bin/python"
"$py" -c 'import sys; assert sys.version_info[:2] == (3,14), "Use a Python 3.14 venv"'
"$py" -m pip install -r requirements.txt
"$py" -m pip install --no-deps --only-binary=:all: --no-binary=pyvips -r requirements-align.txt valis-wsi==1.2.0
"$py" tools/valis/patch_valis.py
"$py" tools/macos_assets.py "$@"
"$py" tools/macos_launchers.py
