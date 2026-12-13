#!/bin/bash
# Reviewed sequential recovery for groups that failed before claim/test access.
set -euo pipefail
ROOT=/mnt/project/perun2601449/dp_llm_cfd
GROUP="${1:?accuracy group required}"
export USER="${SLURM_JOB_USER:-lutoke823}" LOGNAME="${SLURM_JOB_USER:-lutoke823}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME="$ROOT/results/llm_confirmatory/confirmatory_20261202_run_v1/cache_measurement_recovery_$SLURM_JOB_ID"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
exec "$ROOT/envs/training-torch-2.12-cu130/bin/python" -B \
  "$ROOT/test/training/recover_confirmatory_accuracy_group_v1.py" --group "$GROUP"
