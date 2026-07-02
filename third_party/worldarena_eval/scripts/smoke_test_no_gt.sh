#!/usr/bin/env bash
# 无 GT 冒烟测试：ep1-2，7 维 evaluate + VLM（跳过 motion_smoothness 加速）
set -euo pipefail

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "${PKG}/scripts/common.sh"

load_smoke_defaults
DATASET_ROOT="$(yaml_get official_dataset_root)"
ENV_NAME="$(yaml_get conda.no_gt)"

conda_activate "${ENV_NAME}"
export PYTHONUNBUFFERED=1

echo "=== smoke test: ${EVAL_ROOT} ep1-2 (env=${ENV_NAME}) ==="

python "${PKG}/lib/prepare_eval.py" \
  --video-dir "${VIDEO_DIR}" \
  --dataset-root "${DATASET_ROOT}" \
  --out-dir "${EVAL_ROOT}" \
  --episodes "${EPISODES}" \
  --gt-stub-only

python "${PKG}/lib/patch_summary_official.py" \
  --eval-root "${EVAL_ROOT}" \
  --official-root "${DATASET_ROOT}" \
  --video-dir "${VIDEO_DIR}"

# 7 维（不含 motion_smoothness，避免 VFIMamba 耗时）
bash "${PKG}/no_gt/run_evaluate.sh" --eval-root "${EVAL_ROOT}" --gpu "${GPU_EVAL}"

bash "${PKG}/no_gt/run_vlm.sh" --eval-root "${EVAL_ROOT}" --gpu "${GPU_VLM}" --model-name "${MODEL_NAME}"

bash "${PKG}/scripts/finalize_eval_output.sh" \
  --eval-root "${EVAL_ROOT}" \
  --model-name "${MODEL_NAME}"

echo "=== SMOKE OK ==="
echo "eval_root=${EVAL_ROOT}"
echo "results=$(ls -la "${EVAL_ROOT}/results/generated_results.json" 2>/dev/null | awk '{print $5}') bytes"
echo "vlm=$(ls "${EVAL_ROOT}/results_vlm/${MODEL_NAME}/"*.json 2>/dev/null | tail -1)"
