#!/bin/bash
# Raw Wan2.2-TI2V-5B zero-shot baseline (single instruction variant, one plain
# i2v call per episode, 121 frames). Packages with the vendored generate_summary.
#
# Prereq: `pip install -e .` from repo root (makes `motionforge` importable).
#
# Usage:
#   bash scripts/infer/run_raw_baseline.sh <test_dataset_dir> [gpu_ids]
#
# Wan2.2-TI2V-5B weights: set LOCAL_MODEL_PATH env var, or place under ./models.

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# Submission packer: vendored copy first, fall back to the upstream refs/ checkout.
GENERATE_SUMMARY_PY="${REPO_ROOT}/third_party/flowwam/generate_summary.py"
[[ -f "${GENERATE_SUMMARY_PY}" ]] || \
  GENERATE_SUMMARY_PY="${REPO_ROOT}/refs/FlowWAM_WorldArena/inference/generate_summary.py"

if [[ -z "$1" ]]; then
  echo "Usage: bash scripts/infer/run_raw_baseline.sh <test_dataset_dir> [gpu_ids]"
  exit 1
fi
TEST_DATASET_DIR="$1"

if [[ -n "$2" ]]; then
  export CUDA_VISIBLE_DEVICES="$2"
  NUM_GPUS=$(echo "$2" | tr ',' '\n' | wc -l)
else
  NUM_GPUS=$(nvidia-smi -L | wc -l)
  export CUDA_VISIBLE_DEVICES=$(seq -s ',' 0 $((NUM_GPUS - 1)))
fi

export MASTER_PORT=29500
export PYTHONWARNINGS="ignore::UserWarning"

MODEL_NAME="RawWan"
RUN_ID="${RUN_ID:-raw_baseline}"
OUTPUT_DIR="${REPO_ROOT}/outputs/submissions/${RUN_ID}"
LOCAL_MODEL_PATH="${LOCAL_MODEL_PATH:-${REPO_ROOT}/models}"

echo "========== Raw Wan2.2-TI2V-5B Baseline =========="
echo "  GPUs:              ${NUM_GPUS} (${CUDA_VISIBLE_DEVICES})"
echo "  test_dataset_dir:  ${TEST_DATASET_DIR}"
echo "  output_dir:        ${OUTPUT_DIR}"
echo "  local_model_path:  ${LOCAL_MODEL_PATH}"
echo "================================================="

accelerate launch \
    --num_processes=${NUM_GPUS} \
    --num_machines=1 \
    --module motionforge.infer.generate \
    --test_dataset_dir "${TEST_DATASET_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --model_name "${MODEL_NAME}" \
    --local_model_path "${LOCAL_MODEL_PATH}" \
    --instruction_variant 0 \
    --num_output_frames 121 \
    --size 640 480 \
    --fps 24 \
    --num_inference_steps 50 \
    --cfg_scale 5.0 \
    --sigma_shift 5.0 \
    --seed 1

echo ""
echo ">>>>>> Generating summary.json ..."
python "${GENERATE_SUMMARY_PY}" \
    --eval_dir "${OUTPUT_DIR}" \
    --test_dataset_dir "${TEST_DATASET_DIR}" \
    --model_name "${MODEL_NAME}"

echo ""
echo "===== Done. Videos: ${OUTPUT_DIR}/${MODEL_NAME}_test/  Summary: ${OUTPUT_DIR}/summary.json"
