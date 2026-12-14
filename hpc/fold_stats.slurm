#!/bin/bash
#SBATCH --job-name=hcc_fold_stats
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:08:00
#SBATCH --output=logs/%x_%j.out
# Submit from the code/ folder: source hpc/cluster.sh; sbatch "${GPU_SBATCH[@]}" hpc/fold_stats.slurm
cd "${SLURM_SUBMIT_DIR:-$PWD}"   # the code/ folder the job is submitted from
source hpc/_repro_lib.sh
stage_local
export HCC_PRED_DIR="$PWD/results/model_diagnostics/predictions"
python3 fold_stats.py
