#!/bin/bash
# B3: LoRA-merge init + gentle full-FT. (0) validate merged DiT reproduces LoRA
# physics (~37) as a step-0 gate; abort if merge broken. (1) train full-param
# from merged + lr5e-6 on clean50, gate step-2000/3000 — does physics hold or drop?
set -uo pipefail
cd /data/nvme0n1/hzx_workspace/MotionForge-WorldArena
MERGED=ckpt/merged_lora10k/dit.safetensors
ln -sf dit.safetensors ckpt/merged_lora10k/step-0.safetensors
echo "==== [B3] validate merged DiT (step-0) $(date) ===="
CKPT_DIR=ckpt/merged_lora10k TAG=ftmerge STEPS="0" \
  bash scripts/eval/_run_physics_sweep.sh > outputs/eval/gate_ftmerge0.log 2>&1
T0=$(python3 -c "import json;d=json.load(open('outputs/eval/wa15_val250_ftmerge0/results/generated_results.json'));v=[it['video_results_normalized'] for it in d['trajectory_accuracy'][1] if isinstance(it.get('video_results_normalized'),(int,float))];print(round(sum(v)/len(v)*100,1))" 2>/dev/null || echo 0)
echo "[B3] merged step-0 trajectory=$T0 (expect ~37 if merge correct)"
awk "BEGIN{exit !($T0>=25)}" || { echo "[B3] MERGE broken (traj $T0 <25); abort"; exit 1; }
echo "==== [B3] train from merged + lr5e-6 $(date) ===="
TAG=ftmergelr5e6 OUTDIR=ckpt/ft_merge_lr5e6 \
  TRAIN_ARGS="--learning_rate 5e-6 --resume_checkpoint $MERGED" \
  bash scripts/eval/_run_variant.sh
echo "==== [B3] ALL DONE $(date) ===="
