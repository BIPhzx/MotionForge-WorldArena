#!/usr/bin/env bash
# 无 GT 指标：aesthetic / image / subject / background / dynamic / flow / photometric [+ motion]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../scripts/common.sh
source "${SCRIPT_DIR}/../scripts/common.sh"

EVAL_ROOT=""
GPU="${GPU:-0}"
FULL8=0
OVERWRITE=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --eval-root) EVAL_ROOT="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --8-dims) FULL8=1; shift ;;
    --no-overwrite) OVERWRITE=0; shift ;;
    *) echo "Unknown: $1"; exit 1 ;;
  esac
done

require_eval_root

METRICS_YAML="${SCRIPT_DIR}/metrics.yaml"
if [[ "$FULL8" == "1" ]]; then
  METRICS="$(metrics_csv "$METRICS_YAML" default),$(python3 -c "import yaml; print(','.join(yaml.safe_load(open('${METRICS_YAML}'))['evaluate_py']['optional']))")"
else
  METRICS="$(metrics_csv "$METRICS_YAML" default)"
fi

ENV_NAME="$(yaml_get conda.no_gt)"
SKIP_SAM3="$(yaml_get run.skip_sam3_no_gt)"

conda_activate "${ENV_NAME}"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONPATH="${UPSTREAM}:${PYTHONPATH:-}"

if [[ "${SKIP_SAM3}" == "true" ]]; then
  export WORLDARENA_SKIP_SAM3=1
else
  unset WORLDARENA_SKIP_SAM3
fi

cd "${UPSTREAM}"

echo ">>> video_resize"
python processing/video_resize.py --config_path "${EVAL_CFG}"

METRIC_ARR=(${METRICS//,/ })
EVAL_ARGS=(evaluate.py --dimension "${METRIC_ARR[@]}" --config_path "${EVAL_CFG}")
[[ "$OVERWRITE" == "1" ]] && EVAL_ARGS+=(--overwrite)

echo ">>> evaluate.py (no_gt): ${METRICS}"
python "${EVAL_ARGS[@]}"

echo ">>> Done → ${EVAL_ROOT}/results/"
