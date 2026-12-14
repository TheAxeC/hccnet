#!/bin/bash
#SBATCH --job-name=hccnet-patient-figures
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Submit from the project folder (it holds radiologist_code/): source radiologist_code/hpc/cluster.sh; sbatch ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} radiologist_code/hpc/patient_figures.slurm
set -euo pipefail
PROJECT_DIR="${HCCNET_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"   # the folder holding radiologist_code/ (this code/ folder); submit from it
DATA_ROOT="${HCCNET_DATA_DIR:-/deepstore/datasets/bms/hcc_study}"
source "$PROJECT_DIR/radiologist_code/hpc/env_stage.sh"
env_check_archive
[ -f "$DATA_ROOT/labels/labels.csv" ] || { echo 'Missing institutional data; restore cohort group access or set HCCNET_DATA_DIR.'; exit 1; }
WORK="${SCRATCH_ROOT:-/local}/$USER/hccnet_$SLURM_JOB_ID"
mkdir -p "$WORK/env" "$WORK/out" "$WORK/mpl"
trap 'rm -rf "$WORK"' EXIT
export TMPDIR="$WORK" MPLCONFIGDIR="$WORK/mpl" OMP_NUM_THREADS=2
# The packed HCC environment includes its matching Python interpreter.
env_extract "$WORK/env"
env_use "$WORK/env"
cp "$PROJECT_DIR/radiologist_code/patient_figures.py" "$WORK/"
cp -r "$PROJECT_DIR/radiologist_predictions" "$WORK/predictions"
# Read only the eight patients' slices from deepstore; no full-cohort staging.
python3.10 -u "$WORK/patient_figures.py" --data "$DATA_ROOT" --predictions "$WORK/predictions" --out "$WORK/out"
mkdir -p "$PROJECT_DIR/results/patient_figures"
cp -r "$WORK/out/." "$PROJECT_DIR/results/patient_figures/"
echo 'Patient figures complete'
