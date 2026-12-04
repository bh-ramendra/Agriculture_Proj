#!/usr/bin/env bash
# Live recompile when main.tex or figures change.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export PATH="${HOME}/.local/bin:${PATH}"

echo "Watching ${ROOT} (Ctrl-C to stop). Open main.pdf for live preview."
./build.sh || true

# Prefer inotifywait; fallback to polling
if command -v inotifywait >/dev/null 2>&1; then
  while inotifywait -e modify,create,close_write main.tex figures 2>/dev/null; do
    ./build.sh || echo "build failed; waiting for next change"
  done
else
  echo "inotifywait not found; polling every 3s"
  LAST=""
  while true; do
    CUR=$(find main.tex figures -type f -printf '%T@ %p\n' 2>/dev/null | sort | md5sum)
    if [ "$CUR" != "$LAST" ]; then
      LAST=$CUR
      ./build.sh || echo "build failed; waiting"
    fi
    sleep 3
  done
fi
