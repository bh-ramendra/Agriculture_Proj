#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="dataset/processed/models/dinov2_vitb14_pretrain.pth"
mkdir -p "$(dirname "$OUT")"
URL="https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth"
if [[ -f "$OUT" ]]; then
  echo "Already present: $OUT"
  ls -lh "$OUT"
  exit 0
fi
echo "Downloading DINOv2 ViT-B/14 weights to $OUT"
wget -c -O "$OUT" "$URL"
ls -lh "$OUT"
