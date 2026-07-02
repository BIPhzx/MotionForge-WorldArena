#!/bin/bash
# Physics-focused early-checkpoint sweep for the full-FT run. Per checkpoint:
#   gen val250 → prepare/patch → reuse step-42000's (identical) val GT via symlink
#   → episode-sharded gen-side SAM3 tracking (GT skips, already processed)
#   → evaluate.py trajectory_accuracy + depth_accuracy only (skip slow no_gt/VLM/
#     semantic/jepa). Endpoints already known: step-42000 (traj 18.48/depth 82.58),
#   LoRA step-10000 (traj 37.23/depth 91.03). Answers: did physics degrade
#   progressively over steps (A) or was it bad from step-2000 (B)?
set -uo pipefail
cd /data/nvme0n1/hzx_workspace/MotionForge-WorldArena
PKG=third_party/worldarena_eval
DATASET_ROOT="$(readlink -f data/robotwin_clean50/val_worldarena_gt)"
REF_GT="$(readlink -f outputs/eval/wa15_val250_step42000/data/gt_dataset)"   # identical GT, has traj
GT_MP4="${DATASET_ROOT}/data/fixed_scene_task/gt_video"
ALL_GPUS="0,1,2,3,4,5,6,7"
STEPS="${STEPS:-2000 20000}"
CKPT_DIR="${CKPT_DIR:-ckpt/stage1_full_ft}"   # which run's checkpoints to sweep
TAG="${TAG:-step}"                            # output naming prefix (keep distinct per run)

source /cpfs01/hzx_workspace/miniconda3/etc/profile.d/conda.sh
WENV="$(python3 -c "import yaml;print(yaml.safe_load(open('$PKG/config/paths.yaml'))['conda']['no_gt'])")"

for S in $STEPS; do
  CKPT="$CKPT_DIR/step-${S}.safetensors"
  [[ -f "$CKPT" ]] || { echo "[sweep] MISSING $CKPT, skip"; continue; }
  MN="${TAG}${S}_val250"
  GENROOT="outputs/eval/val250_${TAG}${S}"
  GENVID="$GENROOT/${MN}_test"
  EVAL_ROOT="$(readlink -f .)/outputs/eval/wa15_val250_${TAG}${S}"
  echo "================ [sweep] ${TAG}${S} START $(date) ================"

  # 1. generate val250 — run_full_ft.sh needs the `motionforge` env active (it
  #    doesn't activate one itself); steps 3/6 switch to worldarena_metrics.
  conda activate motionforge
  if [[ "$(ls "$GENVID"/*.mp4 2>/dev/null | wc -l)" -ne 250 ]]; then
    MASTER_PORT=$((29580 + (S/1000 % 50))) MODEL_NAME="$MN" OUTPUT_DIR="$GENROOT" \
      bash scripts/infer/run_full_ft.sh data/robotwin_clean50/val_infer "$CKPT" "$ALL_GPUS"
  fi
  N=$(ls "$GENVID"/*.mp4 2>/dev/null | wc -l)
  [[ "$N" -eq 250 ]] || { echo "[sweep] step-$S gen incomplete ($N/250), skip"; continue; }

  # 2. non-padded video symlinks (find_video wants episode{N}.mp4)
  mkdir -p "$EVAL_ROOT"
  VIDEO_DIR="$EVAL_ROOT/videos_nonpadded"; rm -rf "$VIDEO_DIR"; mkdir -p "$VIDEO_DIR"
  for ep in $(seq 0 249); do
    s="$GENVID/episode$(printf '%04d' "$ep").mp4"
    [[ -f "$s" ]] && ln -sf "$(readlink -f "$s")" "$VIDEO_DIR/episode${ep}.mp4"
  done

  # 3. prepare + patch (worldarena env + libstdc++) — builds gen frames + config
  conda activate "$WENV"
  export PYTHONUNBUFFERED=1 LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
  python "$PKG/lib/prepare_eval.py" --video-dir "$VIDEO_DIR" --dataset-root "$DATASET_ROOT" \
    --out-dir "$EVAL_ROOT" --episodes 0-249 || { echo "[sweep] step-$S prepare FAILED"; continue; }
  python "$PKG/lib/patch_summary_official.py" --eval-root "$EVAL_ROOT" \
    --official-root "$DATASET_ROOT" --video-dir "$VIDEO_DIR" || { echo "[sweep] step-$S patch FAILED"; continue; }

  # 4. reuse identical val GT (frames + traj) via symlink → GT tracking skips
  rm -rf "$EVAL_ROOT/data/gt_dataset"
  ln -s "$REF_GT" "$EVAL_ROOT/data/gt_dataset"

  # 5. sharded gen-side tracking (GT already-processed via symlink → skips), 8 GPUs
  bash scripts/eval/_shard_tracking_val42k.sh --eval-root "$EVAL_ROOT" --gpus "$ALL_GPUS" --n-eps 250

  # 6. trajectory + depth only (direct evaluate.py, skip semantic/Qwen)
  conda activate "$WENV"
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="$(readlink -f "$PKG/upstream"):${PYTHONPATH:-}"
  ( cd "$PKG/upstream"
    MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29680 + (S/1000 % 50))) CUDA_VISIBLE_DEVICES=0 \
      python evaluate.py --dimension trajectory_accuracy depth_accuracy \
        --config_path "$EVAL_ROOT/worldarena_eval_config.yaml" --overwrite
  ) || echo "[sweep] step-$S evaluate FAILED"

  # 7. report
  python3 - "$EVAL_ROOT/results/generated_results.json" "$S" <<'PY'
import json,sys
p,s=sys.argv[1],sys.argv[2]
try:
    d=json.load(open(p))
    def g(k):
        v=d.get(k); return round(v[0]*100,2) if isinstance(v,list) else (round(v*100,2) if isinstance(v,(int,float)) else None)
    print(f"[sweep] >>> step-{s}: trajectory={g('trajectory_accuracy')}  depth={g('depth_accuracy')}")
except Exception as e:
    print(f"[sweep] step-{s} parse error: {e}")
PY
  echo "================ [sweep] step-${S} DONE $(date) ================"
done
echo "================ [sweep] ALL DONE $(date) ================"
