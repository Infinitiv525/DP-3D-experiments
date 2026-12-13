#!/bin/bash
# Submitted only by the authorization-gated confirmatory_submit.py, on hold first.
set -euo pipefail
ROOT="$1"
export USER="${SLURM_JOB_USER:-lutoke823}" LOGNAME="${SLURM_JOB_USER:-lutoke823}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME="$5/cache_$SLURM_JOB_ID"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
mkdir -p "$XDG_CACHE_HOME"
exec "$ROOT/envs/llm-feasibility-20261021/bin/python" -B "$ROOT/test/llm/confirmatory_execution.py" \
    --root "$ROOT" --manifest "$2" --freeze "$3" --authorization "$4" \
    --output "$5" --stage "$6" --label "$7"
