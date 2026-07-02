#!/bin/bash
# Offline EWMScore on a generated video dir (v2 §7). Priority: Motion three
# (motionforge.eval.motion, P0) -> IF/SA (eval.vlm_judge) -> rest (eval.metrics,
# GT-dependent ones need the GT-val split). Aggregate via eval.ewmscore.
#
# Usage:
#   bash scripts/eval/run_offline_eval.sh <video_dir> [gt_val_dir]
#
# STUB — implement Motion three FIRST (D2); it gates training decisions.
echo "[run_offline_eval] STUB — see v2 §7. Implement motionforge.eval.motion first."
exit 1
