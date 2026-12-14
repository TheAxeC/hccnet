#!/bin/bash
#SBATCH --job-name=hcc_wholecohort_tiny
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-3
# Submit from the code/ folder: source hpc/cluster.sh; sbatch "${GPU_SBATCH[@]}" hpc/wholecohort_tiny.slurm
#
# Score the WHOLE cohort (243 patients) at every month horizon with the tiny encoder for every
# sequence, so that no encoder size is chosen on the 58 held-out patients. The development patients
# trained the model, so this describes the cohort and does not validate on unseen data.
#
# Only fold 0 is retained, so each task is a single model. Task 0 (DW-MRI tiny) repeats the
# configuration already in results_allpatients/ and checks that the run reproduces it.
#
# Output goes to results_allpatients_tiny/, which carries a model_weights symlink to the real
# weights directory, so no earlier output is overwritten.
cd "${SLURM_SUBMIT_DIR:-$PWD}"   # the code/ folder the job is submitted from
source hpc/_repro_lib.sh
stage_local
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

MODS=(dwi t1dce t1iop_only t2_only)
SIZES=(tiny tiny tiny tiny)
M=${MODS[$SLURM_ARRAY_TASK_ID]}
A=${SIZES[$SLURM_ARRAY_TASK_ID]}
MODLIST=$(modlist_for $M)
SUFFIX="${M}_${A}_paper_ft"
OUT="$PWD/results_allpatients_tiny"

mkdir -p "$OUT"
ln -sfn "$WEIGHTS_DIR" "$OUT/model_weights"

N=$(ls $WEIGHTS_DIR/weights_fold*_${SUFFIX}.pth 2>/dev/null | wc -l)
if [ "$N" -eq 0 ]; then echo "ABORT: no checkpoints for $SUFFIX"; exit 1; fi
echo "##### WHOLE COHORT [task ${SLURM_ARRAY_TASK_ID}]: mod=$M arch=$A suffix=$SUFFIX ($N ckpt) #####"; date

torchrun --nnodes=1 --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:${RDZV_PORT} \
  --rdzv_id=hcc-${SLURM_JOB_ID} --nproc_per_node=1 test.py $REPRO_ARCH \
  --distributed --arch $A --mod-list $MODLIST --batch-size 4 --suffix $SUFFIX \
  --results-dir "$OUT" --score-all-patients --save-prefixes --month-horizons

date; echo "##### WHOLE COHORT DONE #####"
