#!/usr/bin/env bash
# 有 GT 指标：SAM3 tracking（生成 + GT）后跑 trajectory / depth / semantic [+ psnr / ssim]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../scripts/common.sh
source "${SCRIPT_DIR}/../scripts/common.sh"

EVAL_ROOT=""
GPU="${GPU:-0}"
OVERWRITE=1
INCLUDE_REF=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --eval-root) EVAL_ROOT="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --no-overwrite) OVERWRITE=0; shift ;;
    --with-psnr-ssim) INCLUDE_REF=1; shift ;;
    *) echo "Unknown: $1"; exit 1 ;;
  esac
done

require_eval_root

METRICS_YAML="${SCRIPT_DIR}/metrics.yaml"
METRICS="$(metrics_csv "$METRICS_YAML" core)"
if [[ "$INCLUDE_REF" == "1" ]]; then
  METRICS="${METRICS},$(metrics_csv "$METRICS_YAML" reference)"
fi

ENV_NAME="$(yaml_get conda.no_gt)"
conda_activate "${ENV_NAME}"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONPATH="${UPSTREAM}:${PYTHONPATH:-}"
unset WORLDARENA_SKIP_SAM3

cd "${UPSTREAM}"

METRIC_ARR=(${METRICS//,/ })
EVAL_ARGS=(evaluate.py --dimension "${METRIC_ARR[@]}" --config_path "${EVAL_CFG}")
[[ "$OVERWRITE" == "1" ]] && EVAL_ARGS+=(--overwrite)

echo ">>> evaluate.py (with_gt): ${METRICS}"
python "${EVAL_ARGS[@]}"

echo ">>> Done → ${EVAL_ROOT}/results/"
