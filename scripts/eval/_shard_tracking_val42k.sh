#!/bin/bash
# Parallel SAM3 detection_tracking, episode-sharded across GPUs, for any val eval
# root. detection_tracking.py is resumable (skips episodes whose traj.npy exists),
# so pre-staged GT traj is skipped and only the gen side is computed. Mirrors
# with_gt/run_tracking.sh's invocation (gen = no flag, GT = --detect_gt) + adds
# CUDA_VISIBLE_DEVICES + --episodes.
#
# Usage: bash scripts/eval/_shard_tracking_val42k.sh \
#          [--eval-root <dir>] [--gpus 0,1,..] [--n-eps 250]
set -uo pipefail
cd /data/nvme0n1/hzx_workspace/MotionForge-WorldArena
UPSTREAM=third_party/worldarena_eval/upstream

EVAL_ROOT="outputs/eval/wa15_val250_step42000"
GPUS="0,1,2,3,4,5,6,7"
N_EPS=250
while [[ $# -gt 0 ]]; do case "$1" in
  --eval-root) EVAL_ROOT="$2"; shift 2 ;;
  --gpus) GPUS="$2"; shift 2 ;;
  --n-eps) N_EPS="$2"; shift 2 ;;
  *) echo "Unknown: $1"; exit 1 ;;
esac; done

CFG="$(readlink -f "$EVAL_ROOT/worldarena_eval_config.yaml")"
LOGDIR="$EVAL_ROOT/shard_tracking_logs"; mkdir -p "$LOGDIR"

source /cpfs01/hzx_workspace/miniconda3/etc/profile.d/conda.sh
conda activate worldarena_metrics
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$(readlink -f "$UPSTREAM"):${PYTHONPATH:-}"
unset WORLDARENA_SKIP_SAM3

IFS=',' read -ra GA <<< "$GPUS"; K=${#GA[@]}
per=$(( (N_EPS + K - 1) / K ))
DT="$(readlink -f "$UPSTREAM")/processing/detection_tracking.py"
echo "================ [shard-tracking] START $EVAL_ROOT $(date) ================"
pids=(); shard=0
for g in "${GA[@]}"; do
  lo=$(( shard*per )); hi=$(( lo+per-1 )); (( hi>=N_EPS )) && hi=$(( N_EPS-1 ))
  (( lo>=N_EPS )) && break
  sl="${lo}-${hi}"
  (
    cd "$UPSTREAM"
    echo "[GPU$g eps$sl] gen $(date)"
    CUDA_VISIBLE_DEVICES="$g" python "$DT" --config_path "$CFG" --episodes "$sl"
    echo "[GPU$g eps$sl] GT $(date)"
    CUDA_VISIBLE_DEVICES="$g" python "$DT" --config_path "$CFG" --episodes "$sl" --detect_gt
    echo "[GPU$g eps$sl] DONE $(date)"
  ) > "$LOGDIR/gpu${g}_${sl}.log" 2>&1 &
  pids+=($!); shard=$(( shard+1 ))
done
FAIL=0; for p in "${pids[@]}"; do wait "$p" || FAIL=1; done
echo "================ [shard-tracking] ALL DONE (fail=$FAIL) $(date) ================"
