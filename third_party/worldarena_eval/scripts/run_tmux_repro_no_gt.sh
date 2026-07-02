#!/usr/bin/env bash
# tmux 后台跑无 GT 11 维官方复现（ep1-1000）
set -euo pipefail

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${SESSION:-wow_repro_nogt}"
ATTACH="${1:-}"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "Session '${SESSION}' already exists."
  if [[ "${ATTACH}" == "attach" ]]; then
    tmux attach -t "${SESSION}"
  else
    echo "  attach: bash scripts/run_tmux_repro_no_gt.sh attach"
    echo "  logs:   tail -f ${PKG}/logs/repro_no_gt_*.log"
  fi
  exit 0
fi

LOG_DIR="${PKG}/logs"
mkdir -p "${LOG_DIR}"

tmux new-session -d -s "${SESSION}" -n repro \
  "bash ${PKG}/scripts/run_official_repro_no_gt.sh; echo '=== EXIT $? ==='; exec bash"

echo "Started tmux session: ${SESSION}"
echo "  attach: bash ${PKG}/scripts/run_tmux_repro_no_gt.sh attach"
echo "  logs:   tail -f ${LOG_DIR}/repro_no_gt_*.log"
echo "  kill:   tmux kill-session -t ${SESSION}"

if [[ "${ATTACH}" == "attach" ]]; then
  tmux attach -t "${SESSION}"
fi
