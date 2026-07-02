#!/bin/bash
# B3-hilr — the LAST open door. Gentle lr5e-6 full-FT from the LoRA-merged good init
# PRESERVED physics (traj ~40/depth ~93 >= LoRA) but only TREAD WATER on headroom
# (IF 3.61 / interaction 3.36 vs LoRA 3.57 / 3.32 — flat, noise-level). i.e. lr5e-6
# is gentle enough to hold physics precisely because it barely moves the weights, so
# it learns nothing new either. Question: is there a HIGHER LR (here 2e-5, 4x the safe
# 5e-6) that — from the SAME good init — actually LIFTS IF/interaction while STILL
# holding physics? If yes -> full-FT-from-good-init can beat LoRA (GO, push further).
# If higher LR re-breaks physics -> the safe LR is necessarily too gentle to learn ->
# full-FT is a dead end on 5B/clean50 (NO-GO, stay LoRA+SR). Early-gate: train merged
# -> step-2500, physics sweep (traj/depth) + VLM (IF/interaction) on the same gen.
set -uo pipefail
cd /data/nvme0n1/hzx_workspace/MotionForge-WorldArena
PKG=third_party/worldarena_eval
MERGED=ckpt/merged_lora10k/dit.safetensors
OUTDIR=ckpt/ft_merge_lr2e5
TAG=ftmergelr2e5
[[ -f "$MERGED" ]] || { echo "[hilr] MISSING $MERGED"; exit 1; }
mkdir -p "$OUTDIR"

echo "==== [hilr] train from merged (good init), lr2e-5, clean50 -> ~step-2540 $(date) ===="
# resume_checkpoint = merged good-init weights; resume_step auto-parses to 0 (fresh
# 2540-step schedule from those weights). save_steps 500 -> 500,1000,...,2500.
bash scripts/train/full_ft.sh \
  --dataset_metadata_path data/robotwin_clean50/meta/metadata_stage1.csv \
  --num_epochs 10 --save_steps 500 --output_path "$OUTDIR" \
  --learning_rate 2e-5 --resume_checkpoint "$MERGED" --resume_step 0 \
  > "$OUTDIR/train.log" 2>&1 || { echo "[hilr] TRAIN FAILED (see $OUTDIR/train.log)"; exit 1; }

echo "==== [hilr] physics gate step-2500 (gen val250 + traj/depth) $(date) ===="
CKPT_DIR="$OUTDIR" TAG="$TAG" STEPS="2500" \
  bash scripts/eval/_run_physics_sweep.sh > outputs/eval/gate_${TAG}.log 2>&1

echo "==== [hilr] VLM headroom on the step-2500 gen (IF/interaction) $(date) ===="
source /cpfs01/hzx_workspace/miniconda3/etc/profile.d/conda.sh
WENV="$(python3 -c "import yaml;print(yaml.safe_load(open('$PKG/config/paths.yaml'))['conda']['no_gt'])")"
conda activate "$WENV"; export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}" PYTHONUNBUFFERED=1
ER="$(readlink -f outputs/eval/wa15_val250_${TAG}2500)"
MN="${TAG}2500_val250"
if [[ -d "$ER/data/generated_dataset" ]]; then
  bash "$PKG/no_gt/run_vlm.sh" --eval-root "$ER" --gpu 0 --model-name "$MN" || echo "[hilr] VLM failed"
else
  echo "[hilr] WARNING: no prepared gen at $ER (physics gate likely failed); skipping VLM"
fi

echo "==== [hilr] REPORT $(date) ===="
python3 - <<'PY'
import json, os, statistics
from collections import defaultdict
def phys(tag,s):
    p=f"outputs/eval/wa15_val250_{tag}{s}/results/generated_results.json"
    if not os.path.exists(p): return (None,None)
    d=json.load(open(p)); out={}
    for k in ("trajectory_accuracy","depth_accuracy"):
        v=d.get(k)
        if isinstance(v,list):
            n=[e.get("video_results_normalized") for e in v[1] if isinstance(e,dict) and isinstance(e.get("video_results_normalized"),(int,float))]
            out[k]=round(100*statistics.mean(n),2) if n else None
    return (out.get("trajectory_accuracy"),out.get("depth_accuracy"))
def vlm(tag,s):
    er=f"outputs/eval/wa15_val250_{tag}{s}"
    hit=None
    for root,_,files in os.walk(er):
        for f in files:
            if f.endswith("_summary_val_all_intern.json"): hit=os.path.join(root,f)
    if not hit: return (None,None,None)
    d=json.load(open(hit)); agg=defaultdict(list)
    for e in d:
        for m,v in e.get("metrics",{}).items():
            if isinstance(v,dict) and isinstance(v.get("score"),(int,float)): agg[m].append(v["score"])
    g=lambda m: round(statistics.mean(agg[m]),3) if agg.get(m) else None
    return (g("Instruction_Following"),g("Interaction_Quality"),g("Perspectivity"))
t,z=phys("ftmergelr2e5","2500"); i,q,pp=vlm("ftmergelr2e5","2500")
print("========== hi-LR (2e-5 from good init) step-2500 vs anchors ==========")
print(f"{'run':22s} {'traj':>6s} {'depth':>6s} | {'IF':>6s} {'Inter':>6s} {'Persp':>6s}")
print(f"{'LoRA s10000':22s} {'37.23':>6s} {'91.03':>6s} | {'3.572':>6s} {'3.324':>6s} {'4.092':>6s}")
print(f"{'B3 5e-6 step-6000':22s} {'39.88':>6s} {'93.04':>6s} | {'3.612':>6s} {'3.364':>6s} {'4.16':>6s}")
print(f"{'B3 2e-5 step-2500':22s} {str(t):>6s} {str(z):>6s} | {str(i):>6s} {str(q):>6s} {str(pp):>6s}")
print("\nVERDICT: physics held (traj>=~35) AND IF/interaction clearly > LoRA -> GO (full-FT can beat LoRA).")
print("         physics broke (traj<~25) -> higher LR re-breaks -> full-FT dead end on 5B -> stay LoRA+SR.")
print("         physics held but IF/interaction still flat -> even 4x LR treads water -> stay LoRA+SR.")
PY
echo "==== [hilr] ALL DONE $(date) ===="
