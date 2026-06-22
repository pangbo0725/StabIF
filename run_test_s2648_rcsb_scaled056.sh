#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ -f configs/local.env ]]; then
  set -a
  source configs/local.env
  set +a
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_DEVICE_INDEX="${CUDA_DEVICE_INDEX:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

python scripts/test_s2648_rcsb_scaled056.py
