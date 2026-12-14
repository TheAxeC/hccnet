# Shared tables/helpers for the paper-reproduction array jobs. Source, do not run.
# Sourced after the job cd's to the code/ folder it was submitted from (so paths are repo-relative).

ARCHS=(femto compact pico nano tiny)                        # 5 architectures (paper order F C P N T)
MAIN_GROUPS=(dwi t1dce t1iop t1iop_only t2_only)            # 5 groups, each gets its OWN DINO + decoder
FT_MODS=(dwi t1dce t1iop t1iop_only t2_only)                # 5 modalities fine-tuned + tested (per arch)
FUSES=(fuse_dwi_t1dce fuse_dwi_t1iop fuse_full)             # 3 fusion configs (pico only, own DINO)

# Channel list (--mod-list) for a modality / fusion key.
modlist_for() {
  case "$1" in
    dwi)            echo "DWI_b0 DWI_b150 DWI_b400 DWI_b800" ;;
    t1dce)          echo "T1WI T1A T1V T1D" ;;
    t1iop)          echo "T1W_IP T1W_OOP T2W_TES T2W_TEL" ;;
    t1iop_only)     echo "T1W_IP T1W_OOP" ;;
    t2_only)        echo "T2W_TES T2W_TEL" ;;
    fuse_dwi_t1dce) echo "DWI_b0 DWI_b150 DWI_b400 DWI_b800 T1WI T1A T1V T1D" ;;
    fuse_dwi_t1iop) echo "DWI_b0 DWI_b150 DWI_b400 DWI_b800 T1W_IP T1W_OOP T2W_TES T2W_TEL" ;;
    fuse_full)      echo "DWI_b0 DWI_b150 DWI_b400 DWI_b800 T1WI T1A T1V T1D T1W_IP T1W_OOP T2W_TES T2W_TEL" ;;
    *) echo "UNKNOWN" ;;
  esac
}

# Which pre-trained backbone a fine-tune/test should LOAD. Every modality - including
# the two constituents (T1 in/out-of-phase alone, T2 alone) - now uses its OWN backbone.
# The constituents are genuine standalone modalities: their DINO + decoder are pre-trained
# ONLY on their own 2 channels, so "T1 IOP alone" / "T2 alone" carry no representation
# leakage from the other contrast. (The former reuse of the combined 4-channel t1iop
# backbone both contaminated the standalone claim and broke the strict load - a 4-channel
# decoder stem cannot load into a 2-channel model under the original multi-channel stem.)
pretrain_group_for() {
  echo "$1"
}

WEIGHTS_DIR="$PWD/results/model_weights"   # where the code actually saves (RESULTS_DIR/model_weights)

# Unique per-job torchrun rendezvous port. `torchrun --standalone` (torch 1.13.1) uses a
# FIXED port, so two array tasks co-located on one A40 node collide on the c10d store and
# one dies mid-run with "Broken pipe / RendezvousConnectionError". Deriving the port from
# the (unique) SLURM job id gives each task its own store. Fusion's sequential torchruns
# reuse this port harmlessly (they never overlap in time).
export RDZV_PORT="$(( 20000 + ${SLURM_JOB_ID:-$$} % 40000 ))"

# Node-local staging: the packed env and the training cache go on the compute node's local disk
# ($SCRATCH_ROOT) instead of NFS home, and are removed on exit. This avoids the small-file NFS reads
# of the env and the heavy mmap'd cache I/O, which under concurrent load on NFS can end a job with
# SIGBUS. Checkpoints stay on NFS home: they are the cross-job hand-offs read by later stages on
# other nodes. The env archive is built once by hpc/env_build.sh; hpc/env_stage.sh unpacks it.
# The reproducing architecture config: the original stem and the linear positional encoding.
# The within-contrast DINO augmentation is always on (not a flag). Every reproduction torchrun
# appends $REPRO_ARCH so the whole sweep is consistent.
REPRO_ARCH="--stem-mode original --pe-mode linear"

source "$(dirname "${BASH_SOURCE[0]}")/env_stage.sh"
stage_local() {
  local root="${SCRATCH_ROOT:-/local}/$USER/hccnet_${SLURM_JOB_ID:-$$}"
  export LOCAL_ROOT="$root"               # the job's node-local folder; the training stages put HCCNET_RESULTS_DIR here
  mkdir -p "$root/cache"
  export HCCNET_CACHE_DIR="$root/cache"   # config.py reads this -> CacheSeqDataset on local NVMe
  trap "rm -rf '$root'" EXIT              # clean this job's scratch (env + cache) on exit
  echo "[stage_local] extracting env -> $root/env"; date
  env_extract "$root/env"
  env_use "$root/env"
  date
}
