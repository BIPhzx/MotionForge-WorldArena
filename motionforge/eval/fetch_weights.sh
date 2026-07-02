#!/usr/bin/env bash
# Fetch the model weights the offline Motion metrics need (§7), into models/eval/.
#   - raft-things.pth : RAFT optical flow → Flow Score + Dynamic Degree
#   - VFIMamba.pkl    : VFI model        → Motion Smoothness
# Idempotent: skips files already present. Uses the hf-mirror by default.
set -euo pipefail

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
# hf-mirror is directly reachable; drop the env SOCKS/HTTP proxies (the socks5
# ALL_PROXY otherwise makes hf's httpx require the socksio package).
unset ALL_PROXY all_proxy HTTPS_PROXY https_proxy HTTP_PROXY http_proxy
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEST="${REPO_ROOT}/models/eval"
mkdir -p "${DEST}"

# --- RAFT (flow_score + dynamic_degree) ---
if [ ! -f "${DEST}/raft-things.pth" ]; then
  echo "[fetch] raft-things.pth ..."
  hf download RaphaelLiu/EvalCrafter-Models RAFT/models/raft-things.pth \
    --local-dir "${DEST}/_evalcrafter"
  cp "${DEST}/_evalcrafter/RAFT/models/raft-things.pth" "${DEST}/raft-things.pth"
else
  echo "[fetch] raft-things.pth present, skip"
fi

# --- VFIMamba (motion_smoothness): MCG-NJU/VFIMamba ships it as model.pkl ---
if [ ! -f "${DEST}/VFIMamba.pkl" ]; then
  echo "[fetch] VFIMamba.pkl (MCG-NJU/VFIMamba:model.pkl) ..."
  if hf download MCG-NJU/VFIMamba model.pkl --local-dir "${DEST}/_vfimamba"; then
    cp "${DEST}/_vfimamba/model.pkl" "${DEST}/VFIMamba.pkl"
  else
    echo "[fetch] WARNING: VFIMamba.pkl not fetched. Flow+Dynamic still work;"
    echo "        place VFIMamba.pkl in ${DEST}/ to enable Motion Smoothness."
  fi
else
  echo "[fetch] VFIMamba.pkl present, skip"
fi

# NOTE: the official Motion metrics also need these Python deps (PyPI is blocked
# behind the env proxy here — use the tsinghua mirror with proxies unset):
#   pip install -i https://pypi.tuna.tsinghua.edu.cn/simple easydict decord torchmetrics scipy
#   (easydict: RAFT config; decord: video reader; torchmetrics: SSIM for
#    motion_smoothness; scipy: RAFT utils_core.)

echo "[fetch] done -> ${DEST}"
ls -la "${DEST}"
