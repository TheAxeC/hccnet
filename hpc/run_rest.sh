#!/bin/bash
# Submits the post-DINO chain (decoder -> finetune -> ablation -> baseline -> fusion
# -> test), assuming the 15 DINO hand-offs already exist. This is the tail of
# run_all.sh with the dino stage removed, so the DINO submit-quota can be freed while
# DINO runs. Fire it from a tiny helper job gated on the DINO array:
#   source hpc/cluster.sh; sbatch ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} --dependency=afterok:<DINO_JOBID> --chdir="$PWD" --wrap "bash hpc/run_rest.sh 5"
#   (from the code/ folder; the helper job only submits, so it takes the CPU options)
# By the time DINO finishes the queue has drained, so the ~74 tail tasks fit under the
# 100-task submit cap. cap arg optional (empty = uncapped account limit of 8).
set -e
cd "$(dirname "$0")/.."          # -> the code/ folder
mkdir -p logs
source hpc/cluster.sh
cluster_check gpu cpu python

MAXC="${1:-}"                    # optional max concurrent tasks per stage; empty = uncapped
SUF=""; [ -n "$MAXC" ] && SUF="%$MAXC"
[ -n "$MAXC" ] && echo "capping each stage to $MAXC concurrent tasks" || echo "no cap (account limit, 8)"

# decoder has no dependency: the helper's afterok:DINO already gated this whole script,
# so all 15 DINO hand-offs exist by now.
DEC=$(sbatch --parsable "${GPU_SBATCH[@]}" --array=0-14$SUF hpc/repro_decoder.slurm);                         echo "2 decoder  = $DEC   (15)"
FT=$(sbatch --parsable "${GPU_SBATCH[@]}" --array=0-24$SUF --dependency=afterok:$DEC  hpc/repro_finetune.slurm); echo "3 finetune = $FT    (25)"
ABL=$(sbatch --parsable "${GPU_SBATCH[@]}" --array=0-5$SUF  --dependency=afterok:$FT   hpc/repro_ablation.slurm); echo "4 ablation = $ABL   (6)"
BASE=$(sbatch --parsable "${GPU_SBATCH[@]}" --array=0-24$SUF --dependency=afterok:$ABL  hpc/repro_baseline.slurm); echo "5 baseline = $BASE  (25)"
FUSE=$(sbatch --parsable "${GPU_SBATCH[@]}" --array=0-2$SUF  --dependency=afterok:$BASE hpc/repro_fusion.slurm);   echo "6 fusion   = $FUSE  (3, self-contained)"
# test submitted via a tiny helper after fusion, to stay under the 100-task submit cap.
# The helper job only submits, so it asks for the CPU options; it sources cluster.sh in the code/ folder and passes
# the GPU options to the test array.
TEST=$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} --dependency=afterok:$FUSE --job-name=hcc_test_submit \
  --cpus-per-task=1 --mem=2G --time=00:05:00 --chdir="$PWD" \
  --output=logs/test_submit_%j.out \
  --wrap="bash -c 'source hpc/cluster.sh && sbatch \"\${GPU_SBATCH[@]}\" --array=0-24$SUF hpc/repro_test.slurm'")
echo "7 test     = $TEST  (helper: fires after fusion, then submits the 25 test tasks)"
echo
echo "post-DINO chain submitted."
