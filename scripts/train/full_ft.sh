#!/usr/bin/env bash
# Stage-1 FULL-PARAMETER fine-tune of Wan2.2-TI2V-5B (whole DiT, no LoRA).
#
# Thin wrapper over scripts/train/stage1.sh that just defaults CONFIG to the
# full-FT YAML and the accelerate backend. Everything else (GPU count, CLI
# overrides) flows straight through.
#
#   bash scripts/train/full_ft.sh                         # all 8 GPUs, DDP
#   NUM_GPUS=4 bash scripts/train/full_ft.sh              # subset
#   bash scripts/train/full_ft.sh --learning_rate 5e-6    # one-off override
#
# Backend = plain DDP (env/accelerate/ddp.yaml): bf16 params+grads+Adam states for
# the 5B DiT are ~40GB + activations, well under a 143GB card, so no ZeRO sharding
# is needed — and DeepSpeed is NOT installed in this env. To use ZeRO-2/3 instead
# (e.g. for the 14B A14B base), `pip install deepspeed` then
# `ACCEL_CONFIG=env/accelerate/zero2.yaml bash scripts/train/full_ft.sh`. ZeRO-3
# saving additionally relies on the all-rank gather in
# motionforge/train/checkpoint.py:FullStateModelLogger (already wired) plus
# stage3_gather_16bit_weights_on_model_save in the deepspeed config.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CONFIG="${CONFIG:-configs/train/stage1_full_ft.yaml}"
export ACCEL_CONFIG="${ACCEL_CONFIG:-env/accelerate/ddp.yaml}"

exec bash "${SCRIPT_DIR}/stage1.sh" "$@"
