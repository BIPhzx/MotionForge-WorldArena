#!/bin/bash
# LoRA inference: mirror run_raw_baseline.sh but pass --lora_path so
# motionforge.models.pipeline.build_pipeline loads the trained adapter
# (build_pipeline(device, local_model_path, lora_path) is already wired).
#
# Usage:
#   bash scripts/infer/run_lora.sh <test_dataset_dir> <lora_ckpt> [gpu_ids]
#
# Env overrides:
#   MODEL_NAME   (default: basename of lora_ckpt w/o .safetensors)
#   OUTPUT_DIR   (default: outputs/eval/<MODEL_NAME>)  -> videos in <OUTPUT_DIR>/<MODEL_NAME>_test/
#   CFG_SCALE    (default 5.0)   SIGMA_SHIFT (default 5.0)   SEED (default 1)
#   INSTRUCTION_VARIANT (default 0)
#   LOCAL_MODEL_PATH (default ./models)
#
# Wan2.2-TI2V-5B weights: set LOCAL_MODEL_PATH, or place under ./models.

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
GENERATE_SUMMARY_PY="${REPO_ROOT}/third_party/flowwam/generate_summary.py"
[[ -f "${GENERATE_SUMMARY_PY}" ]] || \
  GENERATE_SUMMARY_PY="${REPO_ROOT}/refs/FlowWAM_WorldArena/inference/generate_summary.py"

if [[ -z "$1" || -z "$2" ]]; then
  echo "Usage: bash scripts/infer/run_lora.sh <test_dataset_dir> <lora_ckpt> [gpu_ids]"
  exit 1
fi
TEST_DATASET_DIR="$1"
LORA_CKPT="$2"
[[ -f "${LORA_CKPT}" ]] || { echo "lora ckpt not found: ${LORA_CKPT}"; exit 1; }

if [[ -n "$3" ]]; then
  export CUDA_VISIBLE_DEVICES="$3"
  NUM_GPUS=$(echo "$3" | tr ',' '\n' | wc -l)
else
  NUM_GPUS=$(nvidia-smi -L | wc -l)
  export CUDA_VISIBLE_DEVICES=$(seq -s ',' 0 $((NUM_GPUS - 1)))
fi

export MASTER_PORT="${MASTER_PORT:-29500}"
export PYTHONWARNINGS="ignore::UserWarning"

MODEL_NAME="${MODEL_NAME:-$(basename "${LORA_CKPT}" .safetensors)}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/eval/${MODEL_NAME}}"
LOCAL_MODEL_PATH="${LOCAL_MODEL_PATH:-${REPO_ROOT}/models}"
CFG_SCALE="${CFG_SCALE:-5.0}"
SIGMA_SHIFT="${SIGMA_SHIFT:-5.0}"
SEED="${SEED:-1}"
INSTRUCTION_VARIANT="${INSTRUCTION_VARIANT:-0}"

echo "========== Wan2.2-TI2V-5B LoRA inference =========="
echo "  GPUs:              ${NUM_GPUS} (${CUDA_VISIBLE_DEVICES})"
echo "  test_dataset_dir:  ${TEST_DATASET_DIR}"
echo "  lora_ckpt:         ${LORA_CKPT}"
echo "  output_dir:        ${OUTPUT_DIR}  (videos in ${MODEL_NAME}_test/)"
echo "  cfg/sigma/seed:    ${CFG_SCALE} / ${SIGMA_SHIFT} / ${SEED}"
echo "==================================================="

accelerate launch \
    --num_processes=${NUM_GPUS} \
    --num_machines=1 \
    --module motionforge.infer.generate \
    --test_dataset_dir "${TEST_DATASET_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --model_name "${MODEL_NAME}" \
    --local_model_path "${LOCAL_MODEL_PATH}" \
    --lora_path "${LORA_CKPT}" \
    --instruction_variant "${INSTRUCTION_VARIANT}" \
    --num_output_frames 121 \
    --size 640 480 \
    --fps 24 \
    --num_inference_steps 50 \
    --cfg_scale "${CFG_SCALE}" \
    --sigma_shift "${SIGMA_SHIFT}" \
    --seed "${SEED}"

echo ""
echo "===== Done. Videos: ${OUTPUT_DIR}/${MODEL_NAME}_test/"
