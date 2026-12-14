#!/bin/bash
#SBATCH --job-name=hccnet-patient-review
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-4%1
#SBATCH --output=logs/%x_%A_%a.out
# Submit from the project folder (it holds radiologist_code/). The reported run used an A100 or RTX 6000 GPU and
# avoided ctit086, ctit088 and ctit092:
#   export GPU_CONSTRAINT='a100|rtx-6000' GPU_EXCLUDE=ctit086,ctit088,ctit092; source radiologist_code/hpc/cluster.sh; sbatch "${GPU_SBATCH[@]}" radiologist_code/hpc/patient_review.slurm
set -euo pipefail
PROJECT_DIR="${HCCNET_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"   # the folder holding radiologist_code/ (this code/ folder); submit from it
source "$PROJECT_DIR/radiologist_code/hpc/radiologist_env.sh"
cp -r "$PROJECT_DIR/radiologist_code" "$WORK/code"
cd "$WORK/code"
SAL_GROUPS=(dwi t1dce t1iop t1iop_only t2_only)
M="${SAL_GROUPS[$SLURM_ARRAY_TASK_ID]}"
case "$M" in
 dwi) MODS=(DWI_b0 DWI_b150 DWI_b400 DWI_b800);;
 t1dce) MODS=(T1WI T1A T1V T1D);;
 t1iop) MODS=(T1W_IP T1W_OOP T2W_TES T2W_TEL);;
 t1iop_only) MODS=(T1W_IP T1W_OOP);;
 t2_only) MODS=(T2W_TES T2W_TEL);;
esac
STEM="${M}_pico_paper_ft"
cp "$PROJECT_DIR/results/model_weights/weights_fold0_${STEM}.pth" "$HCCNET_RESULTS_DIR/model_weights/"
mkdir -p "$WORK/predictions"
cp "$PROJECT_DIR/radiologist_predictions/${STEM}.npz" "$WORK/predictions/"
export HCCNET_PREDICTIONS="$WORK/predictions"
export HCCNET_REVIEW_PATIENTS=PT_042,PT_200,PT_214
export HCCNET_DIAGNOSIS_DATES="$PROJECT_DIR/radiologist_code/review_diagnosis_dates.json"
python3.10 -u patient_saliency.py --stem-mode original --pe-mode linear --arch pico --mod-list "${MODS[@]}" --suffix "$STEM"
mkdir -p "$PROJECT_DIR/results/patient_figures/new_outcomes/saliency"
cp -r "$HCCNET_RESULTS_DIR/patient_saliency/." "$PROJECT_DIR/results/patient_figures/new_outcomes/saliency/"
