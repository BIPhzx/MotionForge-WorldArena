#!/bin/bash
# Multi-GPU VLM (IF / interaction / perspectivity). Upstream VLM_judge.py is single-
# GPU and just iterates os.listdir(video_dir)∩valid_names, so we shard by SPLITTING
# the gen symlinks into N mini eval-roots (each with its own gen_symlinks_official/ +
# a copy of summary.json), run run_vlm.sh on N GPUs in parallel, then merge the N
# per-shard *_summary_val_all_intern.json and print the score means. ~N× faster than
# the single-GPU run_vlm.sh (same env/config/paths, fully reused). Analogue of
# _shard_tracking_val42k.sh for the VLM stage.
# Usage: bash scripts/eval/_shard_vlm.sh <eval_root_with_gen_symlinks> <tag> [ngpu]
set -uo pipefail
cd /data/nvme0n1/hzx_workspace/MotionForge-WorldArena
PKG=third_party/worldarena_eval
SRC_ER="$1"; TAG="$2"; NGPU="${3:-8}"
SRC_GEN="$SRC_ER/gen_symlinks_official"
[[ -d "$SRC_GEN" ]] || SRC_GEN="$SRC_ER/gen_symlinks"
[[ -d "$SRC_GEN" ]] || { echo "[shard-vlm] no gen symlinks under $SRC_ER"; exit 1; }
[[ -f "$SRC_ER/summary.json" ]] || { echo "[shard-vlm] missing $SRC_ER/summary.json"; exit 1; }
[[ -f "$SRC_ER/worldarena_eval_config.yaml" ]] || { echo "[shard-vlm] missing $SRC_ER/worldarena_eval_config.yaml"; exit 1; }

SHARD_BASE="$SRC_ER/vlm_shards"; rm -rf "$SHARD_BASE"; mkdir -p "$SHARD_BASE"
echo "==== [shard-vlm] $SRC_ER -> $NGPU shards $(date) ===="
mapfile -t VIDS < <(ls "$SRC_GEN"/*.mp4 2>/dev/null | sort)
echo "[shard-vlm] ${#VIDS[@]} videos"
for i in $(seq 0 $((NGPU-1))); do
  mkdir -p "$SHARD_BASE/shard$i/gen_symlinks_official"
  cp "$SRC_ER/summary.json" "$SHARD_BASE/shard$i/summary.json"
  cp "$SRC_ER/worldarena_eval_config.yaml" "$SHARD_BASE/shard$i/worldarena_eval_config.yaml"
done
idx=0
for v in "${VIDS[@]}"; do
  g=$((idx % NGPU))
  ln -sf "$(readlink -f "$v")" "$SHARD_BASE/shard$g/gen_symlinks_official/$(basename "$v")"
  idx=$((idx+1))
done

pids=()
for i in $(seq 0 $((NGPU-1))); do
  n=$(ls "$SHARD_BASE/shard$i/gen_symlinks_official"/*.mp4 2>/dev/null | wc -l)
  [[ "$n" -eq 0 ]] && continue
  bash "$PKG/no_gt/run_vlm.sh" --eval-root "$SHARD_BASE/shard$i" --gpu "$i" --model-name "shard$i" \
    > "$SHARD_BASE/shard$i.log" 2>&1 &
  pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "==== [shard-vlm] shards returned (fail=$fail) $(date) ===="

python3 - "$SHARD_BASE" "$TAG" <<'PY'
import json, glob, os, sys, statistics
from collections import defaultdict
base, tag = sys.argv[1], sys.argv[2]
rec=[]
for f in glob.glob(os.path.join(base,"shard*/results_vlm/*/*_summary_val_all_intern.json")):
    rec += json.load(open(f))
agg=defaultdict(list)
for e in rec:
    for m,v in e.get("metrics",{}).items():
        if isinstance(v,dict) and isinstance(v.get("score"),(int,float)): agg[m].append(v["score"])
os.makedirs(os.path.join(base,"merged"),exist_ok=True)
json.dump(rec, open(os.path.join(base,"merged/summary_all_intern.json"),"w"))
print(f"[shard-vlm] merged {len(rec)} videos -> {base}/merged/summary_all_intern.json")
for m in ("Instruction_Following","Interaction_Quality","Perspectivity"):
    s=agg.get(m); print(f"  {m}: {round(statistics.mean(s),3) if s else None} (n={len(s or [])})")
PY
echo "==== [shard-vlm] DONE $(date) ===="
