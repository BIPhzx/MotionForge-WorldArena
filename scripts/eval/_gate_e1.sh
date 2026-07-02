#!/bin/bash
# Wait for E1 (ft_clean_lr1e5) training to finish, then run val250 physics gate
# on step-2000 (compare vs combined full-FT 13.13) + step-3000 (final), on freed GPUs.
set -uo pipefail
cd /data/nvme0n1/hzx_workspace/MotionForge-WorldArena
echo "[gate-e1] waiting for E1 training to exit $(date)"
while pgrep -f "train\.train.*ft_clean_lr1e5" >/dev/null 2>&1; do sleep 60; done
echo "[gate-e1] training done; GPUs free. starting physics gate $(date)"
sleep 20
CKPT_DIR=ckpt/ft_clean_lr1e5 TAG=ftclean STEPS="2000 3000" \
  bash scripts/eval/_run_physics_sweep.sh
echo "[gate-e1] DONE $(date)"
