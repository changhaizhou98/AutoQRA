#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec python -m autoqra --lf_eval_mode proxy --preset qwen3-4b \
  --phase2_pop 12 --phase2_generations 4 --budget_bytes 1800000000 \
  --outdir results/proxy "$@"
