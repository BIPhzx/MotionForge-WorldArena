#!/usr/bin/env bash
# 无 GT 官方对齐复现：11 维（8×evaluate + 3×VLM），评测 episode 范围为 1 到 1000
set -euo pipefail

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "${PKG}/scripts/common.sh"

load_run_defaults
DATASET_ROOT="$(yaml_get official_dataset_root)"

LOG_DIR="${PKG}/logs"
MAIN_LOG="${LOG_DIR}/repro_no_gt_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "${LOG_DIR}" "${PKG}/output"
ENV_NAME="$(yaml_get conda.no_gt)"
conda_activate "${ENV_NAME}"
export PYTHONUNBUFFERED=1
exec > >(tee -a "${MAIN_LOG}") 2>&1

echo "=== repro_no_gt start $(date -Is) ==="
echo "EVAL_ROOT=${EVAL_ROOT}"
echo "VIDEO_DIR=${VIDEO_DIR}"
echo "EPISODES=${EPISODES}"
echo "MODEL_NAME=${MODEL_NAME}"
echo "GPUs: evaluate=${GPU_EVAL} vlm=${GPU_VLM}"

echo ">>> [1/5] prepare_eval (gt-stub-only, episodes=${EPISODES}, fresh preprocess)"
python "${PKG}/lib/prepare_eval.py" \
  --video-dir "${VIDEO_DIR}" \
  --dataset-root "${DATASET_ROOT}" \
  --out-dir "${EVAL_ROOT}" \
  --episodes "${EPISODES}" \
  --gt-stub-only

echo ">>> [2/5] patch_summary_official"
python "${PKG}/lib/patch_summary_official.py" \
  --eval-root "${EVAL_ROOT}" \
  --official-root "${DATASET_ROOT}" \
  --video-dir "${VIDEO_DIR}"

echo ">>> [3/5] parallel: evaluate (GPU${GPU_EVAL}) + VLM (GPU${GPU_VLM})"
bash "${PKG}/no_gt/run_evaluate.sh" --eval-root "${EVAL_ROOT}" --gpu "${GPU_EVAL}" --8-dims &
PID_EVAL=$!
bash "${PKG}/no_gt/run_vlm.sh" --eval-root "${EVAL_ROOT}" --gpu "${GPU_VLM}" --model-name "${MODEL_NAME}" &
PID_VLM=$!

FAIL=0
wait "${PID_EVAL}" || FAIL=1
wait "${PID_VLM}" || FAIL=1
[[ "${FAIL}" == "1" ]] && echo "WARNING: evaluate or VLM exited non-zero"

echo ">>> [4/5] link VLM output for aggregate"
VLM_SRC="${EVAL_ROOT}/results_vlm/${MODEL_NAME}/${MODEL_NAME}_summary_val_all_intern.json"
VLM_DST="${EVAL_ROOT}/results_vlm/${MODEL_NAME}/${MODEL_NAME}_summary_val_all_official_intern.json"
if [[ -f "${VLM_SRC}" ]]; then
  cp -f "${VLM_SRC}" "${VLM_DST}"
fi

echo ">>> [5/5] finalize → plan_eval_report.json (11 dims)"
bash "${PKG}/scripts/finalize_eval_output.sh" \
  --eval-root "${EVAL_ROOT}" \
  --model-name "${MODEL_NAME}"

echo "=== repro_no_gt done $(date -Is) ==="
echo "Main log: ${MAIN_LOG}"
