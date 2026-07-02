#!/bin/bash
# step-42000 (full-FT) Phase 1+2: generate val250 + 1000-ep test, then run the
# 11-dim (test) and 15-dim (val250) evals. 8 GPUs, cfg5. Each stage gated on the
# prior producing the expected file count. Eval envs are self-activated by the
# sub-scripts. Run AFTER the smoke validates --full_dit_ckpt.
set -uo pipefail
cd /data/nvme0n1/hzx_workspace/MotionForge-WorldArena

CKPT=ckpt/stage1_full_ft/step-42000.safetensors
ALL_GPUS="0,1,2,3,4,5,6,7"

TEST_OUT=outputs/eval/test_step42000
VAL_OUT=outputs/eval/val250_step42000
TEST_VIDEOS="$TEST_OUT/step-42000_test"
VAL_VIDEOS="$VAL_OUT/step-42000_val250_test"

echo "================ [step42000 gen+eval] START $(date) ================"

# --- Phase 1a: generate 1000-ep test ---
echo ">>> [1a] generate test 1000 (8 GPUs, cfg5) $(date)"
MASTER_PORT=29572 MODEL_NAME=step-42000 OUTPUT_DIR="$TEST_OUT" \
  bash scripts/infer/run_full_ft.sh data/worldarena_track1 "$CKPT" "$ALL_GPUS"
N=$(ls "$TEST_VIDEOS"/*.mp4 2>/dev/null | wc -l)
echo "[1a] test videos = $N / 1000"
[[ "$N" -eq 1000 ]] || { echo "[ABORT] test gen incomplete ($N/1000)" >&2; exit 1; }

# --- Phase 1b: generate val250 ---
echo ">>> [1b] generate val250 (8 GPUs, cfg5) $(date)"
MASTER_PORT=29573 MODEL_NAME=step-42000_val250 OUTPUT_DIR="$VAL_OUT" \
  bash scripts/infer/run_full_ft.sh data/robotwin_clean50/val_infer "$CKPT" "$ALL_GPUS"
M=$(ls "$VAL_VIDEOS"/*.mp4 2>/dev/null | wc -l)
echo "[1b] val videos = $M / 250"
[[ "$M" -eq 250 ]] || { echo "[ABORT] val gen incomplete ($M/250)" >&2; exit 1; }

# --- Phase 2: evals concurrently on disjoint GPUs (eval+eval is light; no train) ---
echo ">>> [2a] test 11-dim eval (GPUs 0-4) $(date)"
bash scripts/eval/score_testset_11dim.sh \
  --videos "$TEST_VIDEOS" \
  --eval-base outputs/eval/wa11_test/step-42000 \
  --model-name step-42000 --episodes-total 1000 --gpus 0,1,2,3,4 \
  > outputs/eval/test_step42000_11dim.log 2>&1 &
P1=$!

echo ">>> [2b] val250 15-dim eval (GPUs 5,6,7) $(date)"
bash scripts/eval/_run_B_val250_baseline_15d.sh \
  --videos "$VAL_VIDEOS" \
  --eval-root outputs/eval/wa15_val250_step42000 \
  --model-name step-42000_val250 --gpus 5,6,7 \
  > outputs/eval/val250_step42000_15dim.log 2>&1 &
P2=$!

FAIL=0; wait "$P1" || FAIL=1; wait "$P2" || FAIL=1
echo "[2] evals done (fail=$FAIL) $(date)"

echo "================ [step42000 gen+eval] DONE $(date) ================"
echo "  test 11-dim : outputs/eval/wa11_test/step-42000/plan_eval_report_merged.json"
echo "  val  15-dim : outputs/eval/wa15_val250_step42000/  (plan_eval_report.json / metric_summary_15d.json)"
