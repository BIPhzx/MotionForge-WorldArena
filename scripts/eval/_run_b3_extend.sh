#!/bin/bash
# B3 EXTEND: B3 (LoRA-merge init + lr5e-6 full-FT) already PASSED the physics gate
# at step-2000 (traj 38.61 / depth 92.80, ~= LoRA 37.23/91.03 — physics preserved).
# Open question: does continuing full-param training actually IMPROVE the headroom
# dims (IF/interaction) — i.e. genuinely learn (a) — or does lr5e-6 just tread water
# (b)? Resume from step-2000 -> step-6000 (another ~4000 full-param steps on clean50),
# save every 500, then physics-gate step-4000 + step-6000 to see whether physics
# HOLDS over the longer horizon (if it holds, next step is a headroom/11-dim eval).
set -uo pipefail
cd /data/nvme0n1/hzx_workspace/MotionForge-WorldArena
OUTDIR=ckpt/ft_merge_lr5e6
RESUME="$OUTDIR/step-2000.safetensors"
[[ -f "$RESUME" ]] || { echo "[b3-extend] MISSING $RESUME; abort"; exit 1; }

echo "==== [b3-extend] resume train $RESUME -> step-6000 (lr5e-6, clean50) $(date) ===="
# num_epochs 24 * 254 steps/epoch = 6096 total; resume_step auto-parsed from
# 'step-2000' in the filename -> trains steps 2000..6096, saving 2500,3000,...,6000.
bash scripts/train/full_ft.sh \
  --dataset_metadata_path data/robotwin_clean50/meta/metadata_stage1.csv \
  --num_epochs 24 --save_steps 500 --output_path "$OUTDIR" \
  --learning_rate 5e-6 --resume_checkpoint "$RESUME" \
  > "$OUTDIR/train_resume.log" 2>&1 || { echo "[b3-extend] TRAIN FAILED (see $OUTDIR/train_resume.log)"; exit 1; }
echo "==== [b3-extend] train done $(date); physics gate step-4000 + step-6000 ===="

CKPT_DIR="$OUTDIR" TAG=ftmergelr5e6 STEPS="4000 6000" \
  bash scripts/eval/_run_physics_sweep.sh > outputs/eval/gate_ftmergelr5e6_extend.log 2>&1

echo "==== [b3-extend] gate done $(date) ===="
# report with the CORRECT normalized aggregate (physics-sweep's own printout uses a
# raw-value parser that over-reports; recompute mean(video_results_normalized)*100).
python3 - <<'PY'
import json, os, statistics
def agg(p, key):
    if not os.path.exists(p): return None
    d = json.load(open(p)); v = d.get(key)
    if not isinstance(v, list): return None
    n = [e["video_results_normalized"] for e in v[1]
         if isinstance(e, dict) and isinstance(e.get("video_results_normalized"), (int, float))]
    return round(100*statistics.mean(n), 2) if n else None
print(f"{'checkpoint':22s} {'trajectory':>11s} {'depth':>8s}")
print("-"*44)
print(f"{'LoRA step-10000':22s} {'37.23':>11s} {'91.03':>8s}")
print(f"{'B3 step-2000':22s} {'38.61':>11s} {'92.80':>8s}")
for S in ("4000","6000"):
    p=f"outputs/eval/wa15_val250_ftmergelr5e6{S}/results/generated_results.json"
    print(f"{'B3 step-'+S:22s} {str(agg(p,'trajectory_accuracy')):>11s} {str(agg(p,'depth_accuracy')):>8s}")
PY
echo "==== [b3-extend] ALL DONE $(date) ===="
