# Source inside a SLURM allocation. Reuse the packed environment on each node.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through sbatch}"
source "$(dirname "${BASH_SOURCE[0]}")/env_stage.sh"
env_check_archive
WORK="${SCRATCH_ROOT:-/local}/$USER/hccnet_$SLURM_JOB_ID"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
export TMPDIR="$WORK" MPLCONFIGDIR="$WORK/mpl" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
echo "Node=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset}"
ENV_CACHE="${SCRATCH_ROOT:-/local}/$USER/hccnet-radiologist-env"
mkdir -p "$ENV_CACHE"
(
  flock 9
  if [ ! -f "$ENV_CACHE/.ready" ] || [ "$ENV_ARCHIVE" -nt "$ENV_CACHE/.ready" ]; then
    find "$ENV_CACHE" -mindepth 1 -maxdepth 1 ! -name .lock -exec rm -rf {} +   # a tree from an older archive
    env_extract "$ENV_CACHE"
    touch "$ENV_CACHE/.ready"
  fi
) 9>"$ENV_CACHE/.lock"
env_use "$ENV_CACHE"
export HCCNET_CACHE_DIR="$WORK/cache" HCCNET_RESULTS_DIR="$WORK/results"
mkdir -p "$HCCNET_RESULTS_DIR/model_weights" "$HCCNET_CACHE_DIR"
