#!/bin/bash
# B3 headroom eval: physics already CONFIRMED preserved (val250 traj ~40/depth ~93,
# >= LoRA through step-6000). Open question: did full-FT actually LIFT the headroom
# dims (Instruction_Following / Interaction_Quality) over LoRA — genuine learning (a)
# — or just tread water (b)? Run the full 15-dim val250 eval on B3 step-4000 &
# step-6000 (REUSING the gate-generated videos, no regen), in PARALLEL on disjoint
# GPU triples (3 GPUs each). Then print IF/interaction/perspectivity/no_gt vs the
# LoRA step-10000 val250 baseline (VLM raw means IF 3.572 / interaction 3.324 /
# persp 4.092; traj 37.23 / depth 91.03 / semantic 87.27).
set -uo pipefail
cd /data/nvme0n1/hzx_workspace/MotionForge-WorldArena

echo "==== [b3-headroom] START $(date) — full 15-dim on B3 step-4000 & step-6000 (parallel) ===="

bash scripts/eval/_run_B_val250_baseline_15d.sh \
  --videos outputs/eval/val250_ftmergelr5e64000/ftmergelr5e64000_val250_test \
  --eval-root outputs/eval/wa15_val250_ftmergelr5e64000_15d \
  --model-name ftmergelr5e64000_val250 --gpus 0,1,2 \
  > outputs/eval/b3_headroom_step4000.log 2>&1 &
P4=$!
bash scripts/eval/_run_B_val250_baseline_15d.sh \
  --videos outputs/eval/val250_ftmergelr5e66000/ftmergelr5e66000_val250_test \
  --eval-root outputs/eval/wa15_val250_ftmergelr5e66000_15d \
  --model-name ftmergelr5e66000_val250 --gpus 3,4,5 \
  > outputs/eval/b3_headroom_step6000.log 2>&1 &
P6=$!

FAIL=0
wait "$P4" || { echo "[b3-headroom] step-4000 eval FAILED"; FAIL=1; }
wait "$P6" || { echo "[b3-headroom] step-6000 eval FAILED"; FAIL=1; }
echo "==== [b3-headroom] both evals returned (fail=$FAIL) $(date); building comparison ===="

python3 - <<'PY'
import json, os, statistics
from collections import defaultdict

def gt_dims(eval_root):
    p=os.path.join(eval_root,"results/generated_results.json")
    if not os.path.exists(p): return {}
    d=json.load(open(p)); out={}
    for k,v in d.items():
        if isinstance(v,list) and len(v)==2 and isinstance(v[1],list):
            n=[e.get("video_results_normalized") for e in v[1]
               if isinstance(e,dict) and isinstance(e.get("video_results_normalized"),(int,float))]
            if n: out[k]=round(100*statistics.mean(n),2)
    return out

def vlm_raw(eval_root):
    hit=None
    for root,_,files in os.walk(os.path.join(eval_root,"results_vlm")) if os.path.isdir(os.path.join(eval_root,"results_vlm")) else []:
        for f in files:
            if f.endswith("_summary_val_all_intern.json"): hit=os.path.join(root,f)
    if not hit:
        # LoRA baseline stores it under results/ too
        for root,_,files in os.walk(eval_root):
            for f in files:
                if f.endswith("_summary_val_all_intern.json"): hit=os.path.join(root,f)
    if not hit: return {}
    d=json.load(open(hit)); agg=defaultdict(list)
    for e in d:
        for m,v in e.get("metrics",{}).items():
            if isinstance(v,dict) and isinstance(v.get("score"),(int,float)): agg[m].append(v["score"])
    return {m:round(statistics.mean(s),3) for m,s in agg.items()}

runs={
 "LoRA step-10000":"outputs/eval/wa15_val250_step10000",
 "B3 step-4000":"outputs/eval/wa15_val250_ftmergelr5e64000_15d",
 "B3 step-6000":"outputs/eval/wa15_val250_ftmergelr5e66000_15d",
}
print("\n===================== B3 vs LoRA — val250 15-dim =====================")
print("--- VLM headroom (raw 1-5 mean; HIGHER=better; the dims with real headroom) ---")
print(f"{'run':16s} {'IF':>7s} {'Interaction':>12s} {'Persp':>7s}")
for name,er in runs.items():
    v=vlm_raw(er)
    print(f"{name:16s} {str(v.get('Instruction_Following','-')):>7s} {str(v.get('Interaction_Quality','-')):>12s} {str(v.get('Perspectivity','-')):>7s}")
print("\n--- GT/no_gt dims (normalized 0-100) ---")
allk=set()
gd={n:gt_dims(er) for n,er in runs.items()}
for v in gd.values(): allk|=set(v)
order=["trajectory_accuracy","depth_accuracy","semantic_alignment","jepa_similarity",
       "instruction_following","interaction_quality","perspectivity",
       "motion_smoothness","dynamic_degree","flow_score",
       "background_consistency","subject_consistency","photometric_consistency",
       "aesthetic_quality","imaging_quality"]
order=[k for k in order if k in allk]+[k for k in sorted(allk) if k not in order]
print(f"{'dim':26s} {'LoRA':>8s} {'B3-4000':>9s} {'B3-6000':>9s}")
for k in order:
    print(f"{k:26s} {str(gd['LoRA step-10000'].get(k,'-')):>8s} {str(gd['B3 step-4000'].get(k,'-')):>9s} {str(gd['B3 step-6000'].get(k,'-')):>9s}")
PY
echo "==== [b3-headroom] ALL DONE $(date) ===="
