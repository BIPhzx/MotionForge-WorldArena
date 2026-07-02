#!/bin/bash
# Stage-2 SeedVR2-3B super-resolution over a dir of Stage-1 mp4s.
# Runs in the dedicated `seedvr` conda env (torch 2.3 + flash_attn), decoupled
# from Stage-1 (motionforge). Multi-GPU via accelerate, resumable.
#
# Usage:
#   bash scripts/infer/run_refine.sh [input_dir] [model_name] [gpu_ids]
#
# Env overrides:
#   OUTPUT_DIR     (default outputs/eval/<model_name>)  -> videos in <OUTPUT_DIR>/<model_name>_test/
#   MAX_EPISODES   (default empty = all; set 50 for pilot)
#   EPISODES       (space-separated episode names; overrides MAX_EPISODES)
#   ALPHA RES_H RES_W SAMPLE_STEPS SEED FPS   (FlowWAM defaults: 0.7 720 1280 1 666 24)
#   REFINER_CKPT_DIR  (default models/seedvr2_3b)
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

INPUT_DIR="${1:-${REPO_ROOT}/outputs/eval/test_step10000/step-10000_test}"
MODEL_NAME="${2:-step-10000_sr}"
if [[ -n "$3" ]]; then
  export CUDA_VISIBLE_DEVICES="$3"
  NUM_GPUS=$(echo "$3" | tr ',' '\n' | wc -l)
else
  NUM_GPUS=$(nvidia-smi -L | wc -l)
  export CUDA_VISIBLE_DEVICES=$(seq -s ',' 0 $((NUM_GPUS - 1)))
fi

OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/eval/${MODEL_NAME}}"
REFINER_CKPT_DIR="${REFINER_CKPT_DIR:-${REPO_ROOT}/models/seedvr2_3b}"
ALPHA="${ALPHA:-0.7}"; RES_H="${RES_H:-720}"; RES_W="${RES_W:-1280}"
SAMPLE_STEPS="${SAMPLE_STEPS:-1}"; SEED="${SEED:-666}"; FPS="${FPS:-24}"
export MASTER_PORT="${MASTER_PORT:-29501}"
export PYTHONWARNINGS="ignore::UserWarning"

source /cpfs01/hzx_workspace/miniconda3/etc/profile.d/conda.sh
conda activate seedvr
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
# Reduce CUDA fragmentation so the refiner fits in the headroom left by any
# co-resident job (e.g. a concurrent training run). Overridable from the env.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

EXTRA=()
if [[ -n "${EPISODES:-}" ]]; then
  EXTRA+=(--episodes ${EPISODES})
elif [[ -n "${MAX_EPISODES:-}" ]]; then
  EXTRA+=(--max_episodes "${MAX_EPISODES}")
fi

echo "========== SeedVR2-3B Stage-2 refine =========="
echo "  GPUs:        ${NUM_GPUS} (${CUDA_VISIBLE_DEVICES})"
echo "  input_dir:   ${INPUT_DIR}"
echo "  output:      ${OUTPUT_DIR}/${MODEL_NAME}_test/"
echo "  ckpt_dir:    ${REFINER_CKPT_DIR}"
echo "  blend/res:   alpha=${ALPHA}  ${RES_H}x${RES_W}  steps=${SAMPLE_STEPS}"
echo "  episodes:    ${EPISODES:-${MAX_EPISODES:-all}}"
echo "==============================================="

accelerate launch \
    --num_processes="${NUM_GPUS}" \
    --num_machines=1 \
    "${SCRIPT_DIR}/refine_seedvr.py" \
    --input_dir "${INPUT_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --model_name "${MODEL_NAME}" \
    --refiner_ckpt_dir "${REFINER_CKPT_DIR}" \
    --alpha "${ALPHA}" \
    --res_h "${RES_H}" --res_w "${RES_W}" \
    --sample_steps "${SAMPLE_STEPS}" \
    --seed "${SEED}" \
    --fps "${FPS}" \
    "${EXTRA[@]}"
