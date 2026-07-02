#!/usr/bin/env bash
# VLM 三维：interaction_quality / perspectivity / instruction_following
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../scripts/common.sh
source "${SCRIPT_DIR}/../scripts/common.sh"

EVAL_ROOT=""
GPU="${GPU:-0}"
MODEL_NAME="${MODEL_NAME:-eval_model}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --eval-root) EVAL_ROOT="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --model-name) MODEL_NAME="$2"; shift 2 ;;
    *) echo "Unknown: $1"; exit 1 ;;
  esac
done

require_eval_root

SUMMARY_JSON="${EVAL_ROOT}/summary.json"
GEN_DIR="${EVAL_ROOT}/gen_symlinks_official"
if [[ ! -d "$GEN_DIR" ]]; then
  GEN_DIR="${EVAL_ROOT}/gen_symlinks"
fi
if [[ ! -f "$SUMMARY_JSON" ]]; then
  echo "Missing $SUMMARY_JSON"
  exit 1
fi

ENV_NAME="$(yaml_get conda.vlm)"
conda_activate "${ENV_NAME}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# env libstdc++ (GLIBCXX_3.4.29) — this node's system /lib64 one is older; needed by
# transformers/torchvision/cv2. (run_evaluate.sh already does this; VLM needs it too.)
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

cd "${UPSTREAM}"

echo ">>> VLM_judge.py"
python VLM_judge.py \
  --model_name "${MODEL_NAME}" \
  --video_dir "${GEN_DIR}" \
  --summary_json "${SUMMARY_JSON}" \
  --metrics all \
  --num_frames 16 \
  --output_root "${EVAL_ROOT}/results_vlm" \
  --tmp_root "${EVAL_ROOT}/tmp_vlm" \
  --config_path "${EVAL_CFG}"

if [[ -f "${EVAL_ROOT}/results_vlm/results.json" ]]; then
  cp -f "${EVAL_ROOT}/results_vlm/results.json" "${EVAL_ROOT}/results/vlm_results.json"
fi
echo ">>> Done → ${EVAL_ROOT}/results/vlm_results.json"
