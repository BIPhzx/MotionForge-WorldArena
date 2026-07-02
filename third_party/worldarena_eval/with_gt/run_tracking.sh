#!/usr/bin/env bash
# GT 指标前置：对生成视频与 GT 视频分别跑 SAM3 detection_tracking
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../scripts/common.sh
source "${SCRIPT_DIR}/../scripts/common.sh"

EVAL_ROOT=""
GPU="${GPU:-0}"
TRACKING_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --eval-root) EVAL_ROOT="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --tracking-only) TRACKING_ONLY=1; shift ;;
    *) echo "Unknown: $1"; exit 1 ;;
  esac
done

require_eval_root

ENV_NAME="$(yaml_get conda.no_gt)"
conda_activate "${ENV_NAME}"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONPATH="${UPSTREAM}:${PYTHONPATH:-}"
unset WORLDARENA_SKIP_SAM3

cd "${UPSTREAM}"

echo ">>> detection_tracking (generated)"
python processing/detection_tracking.py --config_path "${EVAL_CFG}"

echo ">>> detection_tracking (GT)"
python processing/detection_tracking.py --config_path "${EVAL_CFG}" --detect_gt

if [[ "$TRACKING_ONLY" == "1" ]]; then
  echo ">>> tracking-only; skip evaluate.py"
  exit 0
fi

echo ">>> tracking done; run: bash with_gt/run_evaluate.sh --eval-root ${EVAL_ROOT}"
