#!/bin/bash
# Submits the chain from baseline onward (baseline -> fusion -> test), assuming finetune
# and ablation are done. Used to resume after ablation tasks were re-run: fire it from a
# helper gated on afterok of the ablation re-run. cap arg optional.
set -e
cd "$(dirname "$0")/.."          # -> the code/ folder
mkdir -p logs
source hpc/cluster.sh
cluster_check gpu cpu python

MAXC="${1:-}"                    # optional max concurrent tasks per stage; empty = uncapped
SUF=""; [ -n "$MAXC" ] && SUF="%$MAXC"
[ -n "$MAXC" ] && echo "capping each stage to $MAXC concurrent tasks" || echo "no cap (account limit, 8)"

BASE=$(sbatch --parsable "${GPU_SBATCH[@]}" --array=0-24$SUF hpc/repro_baseline.slurm);                        echo "5 baseline = $BASE  (25)"
FUSE=$(sbatch --parsable "${GPU_SBATCH[@]}" --array=0-2$SUF  --dependency=afterok:$BASE hpc/repro_fusion.slurm);   echo "6 fusion   = $FUSE  (3, self-contained)"
# The helper job only submits, so it asks for the CPU options; it sources cluster.sh in the code/ folder and passes
# the GPU options to the test array.
TEST=$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} --dependency=afterok:$FUSE --job-name=hcc_test_submit \
  --cpus-per-task=1 --mem=2G --time=00:05:00 --chdir="$PWD" \
  --output=logs/test_submit_%j.out \
  --wrap="bash -c 'source hpc/cluster.sh && sbatch \"\${GPU_SBATCH[@]}\" --array=0-24$SUF hpc/repro_test.slurm'")
echo "7 test     = $TEST  (helper: fires after fusion, then submits the 25 test tasks)"
echo
echo "baseline-onward chain submitted."
