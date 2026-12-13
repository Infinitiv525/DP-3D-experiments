#!/bin/bash
# Submitted only by the separately authorized confirmatory measurement gate.
set -euo pipefail
ROOT=/mnt/project/perun2601449/dp_llm_cfd
STAGE="${1:?measurement stage required}"
GROUP="${2:-}"
export USER="${SLURM_JOB_USER:-lutoke823}" LOGNAME="${SLURM_JOB_USER:-lutoke823}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME="$ROOT/results/llm_confirmatory/confirmatory_20261202_run_v1/cache_measurement_$SLURM_JOB_ID"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
ARGS=("$STAGE")
if [ -n "$GROUP" ]; then ARGS+=(--group "$GROUP"); fi
exec "$ROOT/envs/training-torch-2.12-cu130/bin/python" -B \
  "$ROOT/test/training/measure_confirmatory_accuracy_v1.py" "${ARGS[@]}"
