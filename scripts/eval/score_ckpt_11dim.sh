#!/usr/bin/env bash
# Score ONE checkpoint's generated videos on the 11 GT-free WorldArena dims
# (8x evaluate.py + 3x Qwen3-VL VLM_judge.py) using the vendored pipeline at
# third_party/worldarena_eval, adapted to our zero-padded val_infer + videos.
#
# Final output: <eval-root>/plan_eval_report.json
#   .metrics.leaderboard_display  -> 11 dims, 0-100
#   .metrics.aggregate            -> 11 dims, 0-1 mean
#   .metrics.per_episode          -> per-episode 11 dims
#
# Usage:
#   bash scripts/eval/score_ckpt_11dim.sh \
#     --videos    outputs/eval/r128_full_sweep/step-10000/step-10000_test \
#     --eval-root outputs/eval/wa11/step-10000 \
#     --model-name step-10000 \
#     --episodes  0-23 \
#     --gpu-eval 0 --gpu-vlm 1
#
# Defaults: --dataset data/robotwin_clean50/val_infer  --episodes 0-23  --pad 4
set -uo pipefail   # NOT -e: record non-zero from evaluate/vlm rather than abort

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PKG="$REPO/third_party/worldarena_eval"
ADAPTER="$REPO/scripts/eval/wa11_adapter.sh"

VIDEOS="" ; DATASET="$REPO/data/robotwin_clean50/val_infer"
EPISODES="0-23" ; EVAL_ROOT="" ; MODEL_NAME="ckpt"
GPU_EVAL=0 ; GPU_VLM=1 ; PAD=4
while [[ $# -gt 0 ]]; do
  case "$1" in
    --videos)     VIDEOS="$2";     shift 2 ;;
    --dataset)    DATASET="$2";    shift 2 ;;
    --episodes)   EPISODES="$2";   shift 2 ;;
    --eval-root)  EVAL_ROOT="$2";  shift 2 ;;
    --model-name) MODEL_NAME="$2"; shift 2 ;;
    --gpu-eval)   GPU_EVAL="$2";   shift 2 ;;
    --gpu-vlm)    GPU_VLM="$2";    shift 2 ;;
    --pad)        PAD="$2";        shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done
[[ -n "$VIDEOS" && -n "$EVAL_ROOT" ]] || { echo "Need --videos and --eval-root"; exit 1; }
mkdir -p "$EVAL_ROOT"
EVAL_ROOT="$(cd "$EVAL_ROOT" && pwd)"

source /cpfs01/hzx_workspace/miniconda3/etc/profile.d/conda.sh
ENV_NAME="$(python3 -c "import yaml;print(yaml.safe_load(open('$PKG/config/paths.yaml'))['conda']['no_gt'])")"

echo "========== score_ckpt_11dim =========="
echo "  videos    : $VIDEOS"
echo "  dataset   : $DATASET"
echo "  episodes  : $EPISODES   (pad=$PAD)"
echo "  eval_root : $EVAL_ROOT"
echo "  model     : $MODEL_NAME"
echo "  env       : $ENV_NAME   GPUs eval=$GPU_EVAL vlm=$GPU_VLM"
echo "======================================"

AD="$EVAL_ROOT/adapter"
echo ">>> [0/5] adapter (non-padded episode views)"
bash "$ADAPTER" --dataset "$DATASET" --videos "$VIDEOS" --out "$AD" --episodes "$EPISODES" --pad "$PAD"

conda activate "$ENV_NAME"
export PYTHONUNBUFFERED=1
# env libstdc++ (GLIBCXX_3.4.29) for prepare_eval/preprocess (cv2/decord/torch) on this node
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

echo ">>> [1/5] prepare_eval"
python "$PKG/lib/prepare_eval.py" \
  --video-dir "$AD/videos" --dataset-root "$AD/dataset" \
  --out-dir "$EVAL_ROOT" --episodes "$EPISODES" --gt-stub-only

echo ">>> [2/5] patch_summary_official (prompts from our val instructions)"
python "$PKG/lib/patch_summary_official.py" \
  --eval-root "$EVAL_ROOT" --official-root "$AD/dataset" --video-dir "$AD/videos"

echo ">>> [3/5] evaluate 8d (GPU$GPU_EVAL) ∥ vlm 3d (GPU$GPU_VLM)"
bash "$PKG/no_gt/run_evaluate.sh" --eval-root "$EVAL_ROOT" --gpu "$GPU_EVAL" --8-dims &
P1=$!
bash "$PKG/no_gt/run_vlm.sh" --eval-root "$EVAL_ROOT" --gpu "$GPU_VLM" --model-name "$MODEL_NAME" &
P2=$!
FAIL=0; wait "$P1" || FAIL=1; wait "$P2" || FAIL=1
[[ "$FAIL" == "1" ]] && echo "WARNING: evaluate or vlm exited non-zero"

echo ">>> [4/5] link VLM official-named json for aggregate"
VS="$EVAL_ROOT/results_vlm/$MODEL_NAME/${MODEL_NAME}_summary_val_all_intern.json"
VD="$EVAL_ROOT/results_vlm/$MODEL_NAME/${MODEL_NAME}_summary_val_all_official_intern.json"
[[ -f "$VS" ]] && cp -f "$VS" "$VD"

echo ">>> [5/5] finalize → plan_eval_report.json (11 dims)"
bash "$PKG/scripts/finalize_eval_output.sh" --eval-root "$EVAL_ROOT" --model-name "$MODEL_NAME"

echo ">>> done: $EVAL_ROOT/plan_eval_report.json"
