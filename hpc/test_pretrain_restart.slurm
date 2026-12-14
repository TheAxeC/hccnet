#!/bin/bash
#SBATCH --job-name=hccnet-restart-test
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
# Submit from the project folder (it holds radiologist_code/): source radiologist_code/hpc/cluster.sh; sbatch ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} radiologist_code/hpc/test_pretrain_restart.slurm
set -euo pipefail
PROJECT_DIR="${HCCNET_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"   # the folder holding radiologist_code/ (this code/ folder); submit from it
source "$PROJECT_DIR/radiologist_code/hpc/radiologist_env.sh"
python3.10 -u "$PROJECT_DIR/radiologist_code/tests/test_pretrain_restart.py"
