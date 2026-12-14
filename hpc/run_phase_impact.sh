#!/bin/bash
# From the cluster project folder (the folder holding radiologist_code/, this code/ folder):
#   bash radiologist_code/hpc/run_phase_impact.sh
# The GPU jobs take the GPU options of hpc/cluster.sh and the summary job the CPU options. The reported phase runs
# avoided the nodes ctit086, ctit088 and ctit092; set GPU_EXCLUDE=ctit086,ctit088,ctit092 to repeat that.
set -euo pipefail
PROJECT_DIR="${HCCNET_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DATA_ROOT="${HCCNET_DATA_DIR:-/deepstore/datasets/bms/hcc_study}"
source "$PROJECT_DIR/radiologist_code/hpc/env_stage.sh"
env_check_archive
for LABEL in labels lirads; do
  [ -f "$DATA_ROOT/labels/$LABEL.csv" ] || { echo "Missing raw cohort labels; restore institutional group access or set HCCNET_DATA_DIR."; exit 1; }
done
[ -d "$DATA_ROOT/nifti" ] || { echo 'Missing raw nifti/ directory.'; exit 1; }
cd "$PROJECT_DIR"
source radiologist_code/hpc/cluster.sh
cluster_check gpu cpu python
RUN="$PROJECT_DIR/results/phase_impact/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN" logs
PREFLIGHT=$(sbatch --parsable "${GPU_SBATCH[@]}" radiologist_code/hpc/phase_preflight.slurm "$RUN")
DINO=$(sbatch --parsable "${GPU_SBATCH[@]}" --dependency="afterok:$PREFLIGHT" radiologist_code/hpc/phase_impact.slurm dino "$RUN")
DECODER=$(sbatch --parsable "${GPU_SBATCH[@]}" --time=16:00:00 --dependency="aftercorr:$DINO" radiologist_code/hpc/phase_impact.slurm decoder "$RUN")
FINETUNE=$(sbatch --parsable "${GPU_SBATCH[@]}" --time=20:00:00 --dependency="aftercorr:$DECODER" radiologist_code/hpc/phase_impact.slurm finetune "$RUN")
SUMMARY=$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} --dependency="afterok:$FINETUNE" radiologist_code/hpc/phase_summary.slurm "$RUN")
printf 'run=%s\npreflight=%s\ndino=%s\ndecoder=%s\nfinetune=%s\nsummary=%s\n' "$RUN" "$PREFLIGHT" "$DINO" "$DECODER" "$FINETUNE" "$SUMMARY" | tee "$RUN/jobs.txt"
