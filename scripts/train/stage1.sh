#!/usr/bin/env bash
# Stage-1 LoRA: Wan2.2-TI2V-5B domain adaptation on RoboTwin clean_50.
#
# All training knobs live in the --config YAML (the experiment definition); this
# launcher only picks the accelerate setup and GPU count. Tweak the YAML for a
# persistent change, or append CLI flags for a one-off override:
#
#   bash scripts/train/stage1.sh                                  # all 8 GPUs
#   NUM_GPUS=4 bash scripts/train/stage1.sh                       # subset
#   CONFIG=configs/train/ablation.yaml bash scripts/train/stage1.sh   # new experiment
#   bash scripts/train/stage1.sh --lora_rank 24 --learning_rate 5e-5  # one-off override
#
# Red line (motionforge.eval.run_motion): every checkpoint must keep Flow/Dynamic
# >= the raw-Wan2.2 baseline (outputs/eval/baseline_motion.json) or stop/rollback.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

CONFIG="${CONFIG:-configs/train/stage1_lora.yaml}"
ACCEL_CONFIG="${ACCEL_CONFIG:-env/accelerate/ddp.yaml}"   # zero2.yaml / zero3.yaml if OOM
NUM_GPUS="${NUM_GPUS:-8}"

accelerate launch \
  --config_file "${ACCEL_CONFIG}" \
  --num_processes "${NUM_GPUS}" \
  -m motionforge.train.train \
  --config "${CONFIG}" \
  "$@"
