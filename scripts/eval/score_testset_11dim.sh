#!/usr/bin/env bash
# Shard a large native-named test set (episode{N}.mp4, 1-based, non-padded) across
# GPUs for 11-dim eval, then merge per-episode → one combined report.
# For the Track-1 submission-style estimate (1000 eps). Uses the vendored pipeline's
# run_official_repro_no_gt.sh per shard (VIDEO_DIR/EPISODES/EVAL_ROOT/GPU overrides),
# each with a unique MASTER_PORT (evaluate.py dist_init); VLM has no dist → shares GPU.
#
# Usage:
#   bash scripts/eval/score_testset_11dim.sh \
#     --videos outputs/eval/test_step10000/step-10000_test \
#     --eval-base outputs/eval/wa11_test/step-10000 \
#     --model-name step-10000 --episodes-total 1000 --gpus 1,2,3,5,6
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PKG="$REPO/third_party/worldarena_eval"

VIDEOS="" ; DATASET="$REPO/data/worldarena_track1" ; EVAL_BASE="" ; MODEL_NAME="model"
N_TOTAL=1000 ; GPUS="1,2,3,5,6"
while [[ $# -gt 0 ]]; do case "$1" in
  --videos) VIDEOS="$2"; shift 2 ;;
  --dataset) DATASET="$2"; shift 2 ;;
  --eval-base) EVAL_BASE="$2"; shift 2 ;;
  --model-name) MODEL_NAME="$2"; shift 2 ;;
  --episodes-total) N_TOTAL="$2"; shift 2 ;;
  --gpus) GPUS="$2"; shift 2 ;;
  *) echo "Unknown: $1"; exit 1 ;;
esac; done
[[ -n "$VIDEOS" && -n "$EVAL_BASE" ]] || { echo "need --videos and --eval-base"; exit 1; }
mkdir -p "$EVAL_BASE"; EVAL_BASE="$(cd "$EVAL_BASE" && pwd)"
# absolutize: the pipeline's common.sh resolves relative VIDEO_DIR against PKG_ROOT
VIDEOS="$(readlink -f "$VIDEOS")"; DATASET="$(readlink -f "$DATASET")"
[[ -d "$VIDEOS" ]] || { echo "videos dir not found: $VIDEOS"; exit 1; }

IFS=',' read -ra GA <<< "$GPUS"; K=${#GA[@]}
per=$(( (N_TOTAL + K - 1) / K ))
echo "Sharding 1..$N_TOTAL into $K shards (~$per each) across GPUs $GPUS"

pids=(); shard=0
for g in "${GA[@]}"; do
  lo=$(( shard*per + 1 )); hi=$(( (shard+1)*per )); (( hi>N_TOTAL )) && hi=$N_TOTAL
  (( lo>N_TOTAL )) && break
  ER="$EVAL_BASE/shard_g${g}"; PORT=$(( 29600 + shard ))
  echo ">>> shard $shard: ep $lo-$hi  GPU $g  port $PORT  -> $ER"
  MASTER_PORT=$PORT WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 \
  VIDEO_DIR="$VIDEOS" EVAL_ROOT="$ER" MODEL_NAME="$MODEL_NAME" \
  EPISODES="$lo-$hi" GPU_EVAL="$g" GPU_VLM="$g" \
    bash "$PKG/scripts/run_official_repro_no_gt.sh" > "$EVAL_BASE/shard_g${g}.log" 2>&1 &
  pids+=($!); shard=$((shard+1))
done

fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "all shards done (fail=$fail)"

echo ">>> merging per-episode across shards"
python3 - "$EVAL_BASE" "$MODEL_NAME" "$N_TOTAL" <<'PY'
import json, glob, os, sys
base, model, ntot = sys.argv[1], sys.argv[2], int(sys.argv[3])
DIMS=["aesthetic_quality","image_quality","subject_consistency","background_consistency",
      "dynamic_degree","flow_score","photometric_consistency","motion_smoothness",
      "interaction_quality","perspectivity","instruction_following"]
merged={}
for rep in sorted(glob.glob(os.path.join(base,"shard_g*","plan_eval_report.json"))):
    pe=json.load(open(rep)).get("metrics",{}).get("per_episode",{})
    merged.update(pe)
print(f"merged episodes: {len(merged)} / {ntot}")
agg={}
for d in DIMS:
    vals=[ep[d] for ep in merged.values() if isinstance(ep.get(d),(int,float))]
    agg[d]=sum(vals)/len(vals) if vals else float('nan')
out={"model":model,"episodes":len(merged),
     "leaderboard_display":{d:round(agg[d]*100,2) for d in DIMS},
     "aggregate":{d:round(agg[d],4) for d in DIMS},
     "mean_11dim_0_100":round(sum(agg.values())/len(agg)*100,2)}
json.dump({"metrics":{"leaderboard_display":out["leaderboard_display"],
                      "aggregate":out["aggregate"],"per_episode":merged},
           "summary":out},
          open(os.path.join(base,"plan_eval_report_merged.json"),"w"), indent=2)
print(f"\n{'dim':28s}{'0-100':>8}")
for d in DIMS: print(f"{d:28s}{out['leaderboard_display'][d]:8.2f}")
print("-"*36); print(f"{'mean 11-dim':28s}{out['mean_11dim_0_100']:8.2f}")
print(f"\nwrote {base}/plan_eval_report_merged.json")
PY
echo ">>> done"
