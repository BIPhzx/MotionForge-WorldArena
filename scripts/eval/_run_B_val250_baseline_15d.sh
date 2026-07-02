#!/bin/bash
# 15-dim WITH-GT eval on the val250 split (250 zero-padded episodes), against the
# fixed val GT (data/robotwin_clean50/val_worldarena_gt). Pairs any generated set
# (LoRA / full-FT / SR) so 15-dim deltas are computable.
#
# Mirrors third_party/worldarena_eval/scripts/run_official_repro.sh's 6 steps, but:
#   - DATASET_ROOT = data/robotwin_clean50/val_worldarena_gt   (the val GT, non-padded)
#   - VIDEO_DIR    = non-padded episode{N}.mp4 symlinks -> the zero-padded gen videos
# Self-contained & reproducible. Each sub-script activates its own conda env.
#
# Usage (defaults reproduce the non-SR step-10000 baseline):
#   bash scripts/eval/_run_B_val250_baseline_15d.sh \
#     [--videos <gen_test_dir>] [--eval-root <dir>] [--model-name <name>] [--gpus nogt,gt,vlm]
set -uo pipefail
cd /data/nvme0n1/hzx_workspace/MotionForge-WorldArena
PKG=third_party/worldarena_eval

SRC_VIDEOS_REL="outputs/eval/val250_step10000/step-10000_val250_test"
EVAL_ROOT_REL="outputs/eval/wa15_val250_step10000"
MODEL_NAME="step-10000_val250"
GPUS="4,5,6"
while [[ $# -gt 0 ]]; do case "$1" in
  --videos) SRC_VIDEOS_REL="$2"; shift 2 ;;
  --eval-root) EVAL_ROOT_REL="$2"; shift 2 ;;
  --model-name) MODEL_NAME="$2"; shift 2 ;;
  --gpus) GPUS="$2"; shift 2 ;;
  *) echo "Unknown arg: $1"; exit 1 ;;
esac; done

DATASET_ROOT="$(readlink -f data/robotwin_clean50/val_worldarena_gt)"
SRC_VIDEOS="$(readlink -f "$SRC_VIDEOS_REL")"
mkdir -p "$EVAL_ROOT_REL"; EVAL_ROOT="$(readlink -f "$EVAL_ROOT_REL")"
EPISODES="0-249"
IFS=',' read -r GPU_NOGT GPU_GT GPU_VLM <<< "$GPUS"
GT_MP4="${DATASET_ROOT}/data/fixed_scene_task/gt_video"

echo "================ [B] START $(date) ================"
echo " dataset_root=$DATASET_ROOT"
echo " src_videos  =$SRC_VIDEOS"
echo " eval_root   =$EVAL_ROOT"

# --- non-padded video view: episode{N}.mp4 -> episodeNNNN.mp4 ---
VIDEO_DIR="${EVAL_ROOT}/videos_nonpadded"
rm -rf "$VIDEO_DIR"; mkdir -p "$VIDEO_DIR"
linked=0
for ep in $(seq 0 249); do
  src=$(printf "%04d" "$ep")
  s="${SRC_VIDEOS}/episode${src}.mp4"
  [[ -f "$s" ]] && { ln -sf "$s" "${VIDEO_DIR}/episode${ep}.mp4"; linked=$((linked+1)); }
done
echo "[B] linked $linked non-padded video symlinks -> $VIDEO_DIR"
[[ "$linked" -eq 250 ]] || { echo "[B] ABORT: expected 250 videos, got $linked" >&2; exit 1; }

# --- conda env for prepare/preprocess (no_gt env + libstdc++), per score_ckpt_11dim.sh ---
source /cpfs01/hzx_workspace/miniconda3/etc/profile.d/conda.sh
ENV_NAME="$(python3 -c "import yaml;print(yaml.safe_load(open('$PKG/config/paths.yaml'))['conda']['no_gt'])")"
conda activate "$ENV_NAME"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

echo ">>> [B 1/6] prepare_eval (real GT, no stub) $(date)"
python "$PKG/lib/prepare_eval.py" \
  --video-dir "$VIDEO_DIR" --dataset-root "$DATASET_ROOT" \
  --out-dir "$EVAL_ROOT" --episodes "$EPISODES" || { echo "[B] prepare_eval FAILED" >&2; exit 1; }

echo ">>> [B 2/6] patch_summary_official $(date)"
python "$PKG/lib/patch_summary_official.py" \
  --eval-root "$EVAL_ROOT" --official-root "$DATASET_ROOT" --video-dir "$VIDEO_DIR" \
  || { echo "[B] patch_summary FAILED" >&2; exit 1; }

# Unique dist ports for evaluate.py (torch dist init defaults to 29500 and
# collides with concurrent eval jobs — a clash once silently dropped dims).
# Derived from GPU id to stay disjoint.
PORT_NOGT=$((29540 + GPU_NOGT)); PORT_GT=$((29560 + GPU_GT))
# evaluate.py does NOT merge across calls: --overwrite wipes generated_results.json
# and rewrites only the requested dims; without it, an existing file makes it skip
# entirely. So no_gt(8) and with_gt(3) overwrite each other unless we preserve each
# and merge them back — aggregate_results.py reads ONLY generated_results.json.
GENRES="$EVAL_ROOT/results/generated_results.json"
NOGT8="$EVAL_ROOT/results/generated_results_no_gt_8dims.json"
WITHGT3="$EVAL_ROOT/results/generated_results_with_gt_3dims.json"
# has_dim <json> <dim>: succeed iff json exists and contains <dim>
has_dim() { python3 -c "import json,sys;d=json.load(open(sys.argv[1]));sys.exit(0 if sys.argv[2] in d else 1)" "$1" "$2" 2>/dev/null; }

echo ">>> [B 3/6] no_gt evaluate 8d (GPU$GPU_NOGT, port$PORT_NOGT) ∥ vlm 3d (GPU$GPU_VLM) $(date)"
MASTER_ADDR=127.0.0.1 MASTER_PORT=$PORT_NOGT \
  bash "$PKG/no_gt/run_evaluate.sh" --eval-root "$EVAL_ROOT" --gpu "$GPU_NOGT" --8-dims &
P1=$!
bash "$PKG/no_gt/run_vlm.sh" --eval-root "$EVAL_ROOT" --gpu "$GPU_VLM" --model-name "$MODEL_NAME" &
P2=$!
FAIL=0; wait "$P1" || FAIL=1; wait "$P2" || FAIL=1
[[ "$FAIL" == "1" ]] && echo "[B] WARNING: no_gt evaluate or vlm exited non-zero"
# Guard on actual content (motion_smoothness = last no_gt dim), not a filename.
if ! has_dim "$GENRES" motion_smoothness; then
  echo "[B] no_gt 8-dim incomplete — retrying serially on port $((PORT_NOGT+50)) $(date)"
  MASTER_ADDR=127.0.0.1 MASTER_PORT=$((PORT_NOGT+50)) \
    bash "$PKG/no_gt/run_evaluate.sh" --eval-root "$EVAL_ROOT" --gpu "$GPU_NOGT" --8-dims \
    || echo "[B] WARNING: no_gt retry exited non-zero"
fi
# Preserve no_gt's 8 dims BEFORE with_gt's --overwrite wipes generated_results.json.
if has_dim "$GENRES" motion_smoothness; then cp -f "$GENRES" "$NOGT8"; else echo "[B] WARNING: no_gt 8-dim STILL missing"; fi
# official-named VLM json for aggregate (same as score_ckpt_11dim.sh step 4)
VS="$EVAL_ROOT/results_vlm/$MODEL_NAME/${MODEL_NAME}_summary_val_all_intern.json"
VD="$EVAL_ROOT/results_vlm/$MODEL_NAME/${MODEL_NAME}_summary_val_all_official_intern.json"
[[ -f "$VS" ]] && cp -f "$VS" "$VD"

echo ">>> [B 4/6] with_gt tracking (gen+GT) GPU$GPU_GT $(date)"
bash "$PKG/with_gt/run_tracking.sh" --eval-root "$EVAL_ROOT" --gpu "$GPU_GT" \
  || { echo "[B] tracking FAILED" >&2; exit 1; }

echo ">>> [B 5/6] with_gt evaluate (trajectory/depth/semantic) GPU$GPU_GT, port$PORT_GT $(date)"
MASTER_ADDR=127.0.0.1 MASTER_PORT=$PORT_GT \
  bash "$PKG/with_gt/run_evaluate.sh" --eval-root "$EVAL_ROOT" --gpu "$GPU_GT" \
  || { echo "[B] with_gt evaluate FAILED" >&2; exit 1; }
# with_gt's --overwrite left generated_results.json with ONLY its 3 dims. Preserve,
# then MERGE no_gt(8)+with_gt(3) back so aggregate_results.py sees all 11.
cp -f "$GENRES" "$WITHGT3"
python3 - "$NOGT8" "$WITHGT3" "$GENRES" <<'PY'
import json, sys, os
nogt_p, withgt_p, out_p = sys.argv[1:4]
merged = {}
for p in (nogt_p, withgt_p):
    if os.path.exists(p):
        merged.update(json.load(open(p)))
json.dump(merged, open(out_p, "w"))
print(f"[B] merged generated_results.json dims: {sorted(merged.keys())}")
PY

echo ">>> [B 5b/6] jepa GPU$GPU_VLM $(date)"
# jepa (videojedi) fetches a JEDi config over the network; transient SSL/network
# blips fail it (not a code bug). Retry a few times.
JEPA_OK=0
for attempt in 1 2 3; do
  if bash "$PKG/with_gt/run_jepa.sh" --eval-root "$EVAL_ROOT" \
       --real-dir "$GT_MP4" --gen-dir "$EVAL_ROOT/gen_symlinks_official" --gpu "$GPU_VLM"; then
    JEPA_OK=1; break
  fi
  echo "[B] jepa attempt $attempt failed — retrying in 10s $(date)"; sleep 10
done
[[ "$JEPA_OK" == "1" ]] || echo "[B] WARNING: jepa failed after retries"

echo ">>> [B 6/6] finalize -> metric_summary_15d.json $(date)"
bash "$PKG/scripts/finalize_eval_output.sh" --eval-root "$EVAL_ROOT" --model-name "$MODEL_NAME"

echo "================ [B] DONE $(date) ================"
echo "[B] baseline 15d summary: $EVAL_ROOT/metric_summary_15d.json"
