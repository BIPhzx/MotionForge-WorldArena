#!/usr/bin/env bash
# 完整复现官方 Wow EWM 15 维（不含 action_following），目标：与 wow_EWMScore_results 差值 ≤1 分
set -euo pipefail

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "${PKG}/scripts/common.sh"

load_run_defaults
DATASET_ROOT="$(yaml_get official_dataset_root)"
GPU_NOGT="${GPU_NOGT:-${GPU_EVAL}}"
GPU_GT="${GPU_GT:-${GPU_EVAL}}"

mkdir -p "${PKG}/output"

echo ">>> [1/6] prepare_eval ep1-1000 + preprocess (fresh frames)"
python "${PKG}/lib/prepare_eval.py" \
  --video-dir "${VIDEO_DIR}" \
  --dataset-root "${DATASET_ROOT}" \
  --out-dir "${EVAL_ROOT}" \
  --episodes "${EPISODES}"

echo ">>> [2/6] patch summary → official Track_1 + gen_symlinks_official"
python "${PKG}/lib/patch_summary_official.py" \
  --eval-root "${EVAL_ROOT}" \
  --official-root "${DATASET_ROOT}" \
  --video-dir "${VIDEO_DIR}"

echo ">>> [3/6] no_gt evaluate (8 dims + motion)"
bash "${PKG}/no_gt/run_evaluate.sh" --eval-root "${EVAL_ROOT}" --gpu "${GPU_NOGT}" --8-dims

echo ">>> [4/6] upstream VLM_judge.py (official script, 16 frames)"
bash "${PKG}/no_gt/run_vlm.sh" --eval-root "${EVAL_ROOT}" --gpu "${GPU_VLM}" --model-name "${MODEL_NAME}"

echo ">>> [5/6] with_gt tracking + evaluate + jepa"
bash "${PKG}/with_gt/run_tracking.sh" --eval-root "${EVAL_ROOT}" --gpu "${GPU_GT}"
bash "${PKG}/with_gt/run_evaluate.sh" --eval-root "${EVAL_ROOT}" --gpu "${GPU_GT}"
GEN_MP4="${EVAL_ROOT}/gen_symlinks_official"
GT_MP4="${DATASET_ROOT}/data/fixed_scene_task/gt_video"
if [[ ! -d "${GT_MP4}" ]]; then
  GT_MP4="${EVAL_ROOT}/data/gt_dataset"
fi
bash "${PKG}/with_gt/run_jepa.sh" \
  --eval-root "${EVAL_ROOT}" \
  --real-dir "${GT_MP4}" \
  --gen-dir "${GEN_MP4}" \
  --gpu "${GPU_VLM}"

echo ">>> [6/6] finalize + compare"
bash "${PKG}/scripts/finalize_eval_output.sh" \
  --eval-root "${EVAL_ROOT}" \
  --model-name "${MODEL_NAME}"
