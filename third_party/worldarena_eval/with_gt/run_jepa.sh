#!/usr/bin/env bash
# JEPA similarity：生成 mp4 vs GT mp4（按 episode stem 对齐）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../scripts/common.sh
source "${SCRIPT_DIR}/../scripts/common.sh"

EVAL_ROOT=""
GPU="${GPU:-0}"
REAL_DIR=""
GEN_DIR=""
EPISODE_RANGE="0-999"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --eval-root) EVAL_ROOT="$2"; shift 2 ;;
    --real-dir) REAL_DIR="$2"; shift 2 ;;
    --gen-dir) GEN_DIR="$2"; shift 2 ;;
    --episodes) EPISODE_RANGE="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    *) echo "Unknown: $1"; exit 1 ;;
  esac
done

if [[ -z "${EVAL_ROOT}" ]]; then
  echo "Usage: $0 --eval-root <path> --real-dir GT_MP4 --gen-dir GEN_MP4 [--gpu 0]"
  exit 1
fi
EVAL_ROOT="$(cd "$EVAL_ROOT" && pwd)"

if [[ -z "$REAL_DIR" || -z "$GEN_DIR" ]]; then
  echo "Need --real-dir and --gen-dir"
  exit 1
fi

JEDI="${UPSTREAM}/JEDi"
OUT="${EVAL_ROOT}/results_jepa"
MODEL_DIR="${JEDI}/pretrained_models"
LINK_REAL="${EVAL_ROOT}/jepa_gt_symlinks"
LINK_GEN="${EVAL_ROOT}/jepa_gen_symlinks"

ENV_NAME="$(yaml_get conda.jepa)"
conda_activate "${ENV_NAME}"
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONUNBUFFERED=1

parse_range() {
  python3 -c "
spec='${EPISODE_RANGE}'.strip()
if '-' in spec:
    a,b=spec.split('-',1); print(' '.join(str(i) for i in range(int(a),int(b)+1)))
else:
    print(' '.join(x.strip() for x in spec.split(',') if x.strip()))
"
}

mkdir -p "${LINK_REAL}" "${LINK_GEN}" "${OUT}"
rm -f "${LINK_REAL}"/*.mp4 "${LINK_GEN}"/*.mp4 2>/dev/null || true

for i in $(parse_range); do
  gt="${REAL_DIR}/episode${i}.mp4"
  gen="${GEN_DIR}/episode${i}.mp4"
  if [[ -f "$gt" && -f "$gen" ]]; then
    ln -sf "$gt" "${LINK_REAL}/episode${i}.mp4"
    ln -sf "$gen" "${LINK_GEN}/episode${i}.mp4"
  fi
done

if [[ ! -f "${MODEL_DIR}/vith16.pth.tar" ]]; then
  echo "ERROR: missing ${MODEL_DIR}/vith16.pth.tar"
  echo "Download: https://dl.fbaipublicfiles.com/jepa/vith16/vith16.pth.tar"
  exit 1
fi

cd "${JEDI}"
python batch.py \
  --real_dir "${LINK_REAL}" \
  --gen_dir "${LINK_GEN}" \
  --output_root "${OUT}" \
  --batch_size 2 \
  --num_workers 2

if [[ -f "${OUT}/results.json" ]]; then
  cp -f "${OUT}/results.json" "${EVAL_ROOT}/results/jepa_similarity.json"
fi
echo ">>> Done → ${EVAL_ROOT}/results/jepa_similarity.json"
