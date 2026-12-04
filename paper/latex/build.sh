#!/usr/bin/env bash
# Compile the Elsevier-style manuscript with user-local tectonic.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

TEXBIN="${HOME}/.local/bin"
export PATH="${TEXBIN}:${PATH}"

if ! command -v tectonic >/dev/null 2>&1; then
  echo "tectonic not found in PATH. Expected ${TEXBIN}/tectonic"
  echo "See SETUP_TEX.md"
  exit 1
fi

# Keep figures in sync with paper/figures
mkdir -p figures
cp -f ../figures/*.png figures/ 2>/dev/null || true

echo "Using: $(command -v tectonic) ($(tectonic --version | head -1))"
tectonic -X compile --keep-logs --keep-intermediates main.tex
ls -la main.pdf
echo "OK: ${ROOT}/main.pdf"
