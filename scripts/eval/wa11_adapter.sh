#!/usr/bin/env bash
# Build non-padded episode{N} symlink views so the vendored WorldArena pipeline
# (which globs episode0.png / episode0.json / episode0.mp4, 0-based, no padding)
# can consume our zero-padded inputs:
#   - val_infer dataset: first_frame/fixed_scene_task/episode0000.png + instructions/.../episode0000.json
#   - generated videos:  <ckpt>/..._test/episode0000.mp4
#
# Keeps the vendored pipeline byte-identical to the verified version — all
# remapping happens in this thin adapter layer.
#
# Usage:
#   bash scripts/eval/wa11_adapter.sh \
#     --dataset data/robotwin_clean50/val_infer \
#     --videos  outputs/eval/r128_full_sweep/step-10000/step-10000_test \
#     --out     outputs/eval/wa11/step-10000/adapter \
#     --episodes 0-23 [--pad 4]
set -euo pipefail

DATASET="" ; VIDEOS="" ; OUT="" ; EPISODES="" ; PAD=4 ; TASK=fixed_scene_task
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --videos)  VIDEOS="$2";  shift 2 ;;
    --out)     OUT="$2";     shift 2 ;;
    --episodes) EPISODES="$2"; shift 2 ;;
    --pad)     PAD="$2";     shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done
[[ -n "$DATASET" && -n "$VIDEOS" && -n "$OUT" && -n "$EPISODES" ]] || {
  echo "Usage: $0 --dataset <val_infer> --videos <ckpt_test_dir> --out <dir> --episodes a-b [--pad 4]"; exit 1; }

parse_eps() {  # "a-b" -> a..b ; "1,3,5" -> 1 3 5
  local s="$1"
  if [[ "$s" == *-* ]]; then seq "${s%-*}" "${s#*-}"; else echo "$s" | tr ',' '\n'; fi
}

DS_FF="$OUT/dataset/first_frame/$TASK"
DS_INS="$OUT/dataset/instructions/$TASK"
VID="$OUT/videos"
rm -rf "$OUT"; mkdir -p "$DS_FF" "$DS_INS" "$VID"

n=0; skipped=0
for ep in $(parse_eps "$EPISODES"); do
  src=$(printf "%0${PAD}d" "$ep")
  sff="$DATASET/first_frame/$TASK/episode${src}.png"
  sin="$DATASET/instructions/$TASK/episode${src}.json"
  svid="$VIDEOS/episode${src}.mp4"
  if [[ ! -f "$sff" || ! -f "$sin" || ! -f "$svid" ]]; then
    skipped=$((skipped+1)); continue
  fi
  ln -sf "$(readlink -f "$sff")"  "$DS_FF/episode${ep}.png"
  ln -sf "$(readlink -f "$sin")"  "$DS_INS/episode${ep}.json"
  ln -sf "$(readlink -f "$svid")" "$VID/episode${ep}.mp4"
  n=$((n+1))
done
echo "adapter: linked $n episodes (skipped $skipped) -> $OUT"
echo "  dataset=$OUT/dataset  videos=$OUT/videos"
