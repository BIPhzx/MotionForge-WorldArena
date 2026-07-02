#!/bin/bash
# Run one Stage-2B variant end-to-end: full-FT train on clean50 (base config) →
# val250 physics gate (step-2000 + step-3000). Blocks until both done so the
# harness re-invokes on completion. Each variant gets its own output dir + tag.
# Usage: TAG=ftlr2e6 OUTDIR=ckpt/ft_clean_lr2e6 TRAIN_ARGS="--learning_rate 2e-6" \
#        bash scripts/eval/_run_variant.sh
set -uo pipefail
cd /data/nvme0n1/hzx_workspace/MotionForge-WorldArena
TAG="${TAG:?need TAG}"; OUTDIR="${OUTDIR:?need OUTDIR}"
TRAIN_ARGS="${TRAIN_ARGS:-}"; NUM_EPOCHS="${NUM_EPOCHS:-12}"; GATE_STEPS="${GATE_STEPS:-2000 3000}"
mkdir -p "$OUTDIR"
echo "==== [variant $TAG] TRAIN start $(date) ===="
bash scripts/train/full_ft.sh \
  --dataset_metadata_path data/robotwin_clean50/meta/metadata_stage1.csv \
  --num_epochs "$NUM_EPOCHS" --save_steps 500 --output_path "$OUTDIR" $TRAIN_ARGS \
  > "$OUTDIR/train.log" 2>&1 || { echo "[variant $TAG] TRAIN FAILED"; exit 1; }
echo "==== [variant $TAG] TRAIN done $(date); GATE start ===="
CKPT_DIR="$OUTDIR" TAG="$TAG" STEPS="$GATE_STEPS" \
  bash scripts/eval/_run_physics_sweep.sh > "outputs/eval/gate_${TAG}.log" 2>&1
echo "==== [variant $TAG] DONE $(date) ===="
python3 - "$TAG" $GATE_STEPS <<'PY'
import json,os,sys
tag=sys.argv[1]
for S in sys.argv[2:]:
    p=f"outputs/eval/wa15_val250_{tag}{S}/results/generated_results.json"
    if os.path.exists(p):
        d=json.load(open(p)); o={}
        for k in ('trajectory_accuracy','depth_accuracy'):
            if k in d and isinstance(d[k],list):
                v=[it.get('video_results_normalized') for it in d[k][1] if isinstance(it.get('video_results_normalized'),(int,float))]
                o[k]=round(sum(v)/len(v)*100,2) if v else None
        print(f"[variant {tag}] step-{S}: {o}")
    else: print(f"[variant {tag}] step-{S}: (no result)")
PY
