#!/usr/bin/env bash
# Build the WebAssembly wheel of ruptures that the static Space ships
# (huggingface/space-static/wheels/). PyPI has no such wheel, and Pyodide does not include
# ruptures. The source is the PyPI sdist, unchanged except for one build requirement:
# `oldest-supported-numpy`, which pyodide-build refuses, becomes `numpy` (the cross-build
# NumPy of the Pyodide version).
#
# Usage: tools/build_ruptures_wasm_wheel.sh [output folder]
# Needs uv, curl and about 1.5 GB in ~/.cache/pyodide-build (Emscripten SDK).
set -euo pipefail

RUPTURES_VERSION="1.1.10"
PYODIDE_VERSION="0.29.5"         # keep equal to PYODIDE_VERSION in worker.js
PYODIDE_BUILD_VERSION="0.39.4"
PYTHON_VERSION="3.13"            # the Python of that Pyodide version

root="$(cd "$(dirname "$0")/.." && pwd)"
output="$(realpath -m "${1:-$root/huggingface/space-static/wheels}")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

uv venv -q --python "$PYTHON_VERSION" "$work/venv"
# shellcheck disable=SC1091
source "$work/venv/bin/activate"
uv pip install -q "pyodide-build==$PYODIDE_BUILD_VERSION" pyodide-cli
pyodide xbuildenv install "$PYODIDE_VERSION"
pyodide xbuildenv install-emscripten
env_script="$(find "$HOME/.cache/pyodide-build" -path "*/$PYODIDE_VERSION/emsdk/emsdk_env.sh" \
  -print -quit)"
# shellcheck disable=SC1090
source "$env_script" >/dev/null

url="$(curl -fsS "https://pypi.org/pypi/ruptures/$RUPTURES_VERSION/json" | python -c \
  "import json, sys; print(next(u['url'] for u in json.load(sys.stdin)['urls'] if u['packagetype'] == 'sdist'))")"
curl -fsSL "$url" | tar -xz -C "$work"
cd "$work/ruptures-$RUPTURES_VERSION"
sed -i 's/"oldest-supported-numpy",/"numpy",/' pyproject.toml
mkdir -p "$output"
SOURCE_DATE_EPOCH="$(stat -c %Y PKG-INFO)" pyodide build -o "$output"
ls -l "$output"/ruptures-*.whl
sha256sum "$output"/ruptures-*.whl
