#!/bin/bash
#SBATCH --job-name=hccnet-review-headers
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Submit from the project folder (it holds radiologist_code/): source radiologist_code/hpc/cluster.sh; sbatch ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} radiologist_code/hpc/review_headers.slurm
# Reads the acquisition headers of the review patients from the raw NIfTI files and writes them to
# results/patient_figures/new_outcomes/acquisition_headers.json of the project folder. It runs the Python of the packed
# env (radiologist_env.sh); the time limit leaves room for the first extract of the env on a node.
set -euo pipefail
PROJECT_DIR="${HCCNET_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"   # the folder holding radiologist_code/ (this code/ folder); submit from it
source "$PROJECT_DIR/radiologist_code/hpc/radiologist_env.sh"
mkdir -p "$PROJECT_DIR/results/patient_figures/new_outcomes"
python3.10 "$PROJECT_DIR/radiologist_code/audit_review_headers.py" > "$PROJECT_DIR/results/patient_figures/new_outcomes/acquisition_headers.json"
