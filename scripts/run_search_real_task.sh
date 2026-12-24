#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec python -m autoqra --recipe smoke --preset qwen2.5-0.5b --quantizer hqq --scorer lm_eval \
  --outdir results/real "$@" --lf_eval_mode real_task
