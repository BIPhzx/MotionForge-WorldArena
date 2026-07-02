#!/bin/bash
# Job A: finish SeedVR2 refine (883->1000) on the full 1000-ep test set,
# then run the full 1000-ep 11-dim GT-free eval on the refined videos.
# GPUs 0,1,2,3 (leaves 4-7 for Job B). Self-contained; each sub-script
# activates its own conda env. Resumable refine; fresh eval-base so the
# 50-ep pilot report (wa11_test_sr/step-10000_sr) is preserved.
set -uo pipefail
cd /data/nvme0n1/hzx_workspace/MotionForge-WorldArena

GPUS="0,1,2,3"
SRC=outputs/eval/test_step10000/step-10000_test
SR_OUT=outputs/eval/step-10000_sr/step-10000_sr_test
EVAL_BASE=outputs/eval/wa11_test_sr_full1000/step-10000_sr

echo "================ [A] START $(date) ================"
echo "[A] resume refine 883->1000 on GPUs $GPUS"
MASTER_PORT=29561 bash scripts/infer/run_refine.sh "$SRC" step-10000_sr "$GPUS"

N=$(ls "$SR_OUT"/*.mp4 2>/dev/null | wc -l)
echo "[A] refine finished; refined mp4 count = $N / 1000  ($(date))"
if [[ "$N" -lt 1000 ]]; then
  echo "[A] ABORT: refine incomplete ($N/1000), not starting eval." >&2
  exit 1
fi

echo "[A] full 1000-ep 11-dim eval -> $EVAL_BASE  ($(date))"
bash scripts/eval/score_testset_11dim.sh \
  --videos "$SR_OUT" \
  --eval-base "$EVAL_BASE" \
  --model-name step-10000_sr \
  --episodes-total 1000 \
  --gpus "$GPUS"

echo "================ [A] DONE $(date) ================"
