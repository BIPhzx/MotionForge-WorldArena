#!/usr/bin/env bash
# 汇总 11 维 plan_eval_report.json 并归档到 output/wow_gen_YYYYMMDD_HHMMSS/
set -euo pipefail

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "${PKG}/scripts/common.sh"

EVAL_ROOT=""
TS=""
COMPARE_OFFICIAL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --eval-root) EVAL_ROOT="$2"; shift 2 ;;
    --timestamp) TS="$2"; shift 2 ;;
    --model-name) MODEL_NAME="$2"; shift 2 ;;
    --compare-official) COMPARE_OFFICIAL=1; shift ;;
    *) echo "Unknown: $1"; exit 1 ;;
  esac
done

if [[ -z "$EVAL_ROOT" ]]; then
  EVAL_ROOT="$(default_eval_root_from_yaml)"
fi
MODEL_NAME="${MODEL_NAME:-$(default_model_name_from_yaml)}"
EVAL_ROOT="$(cd "$EVAL_ROOT" && pwd)"

if [[ -z "$TS" ]]; then
  TS="$(date +%Y%m%d_%H%M%S)"
fi

OUT_DIR="${PKG}/output/wow_gen_${TS}"
mkdir -p "${OUT_DIR}"

echo ">>> aggregate → ${EVAL_ROOT}/plan_eval_report.json"
PYTHONPATH="${PKG}/lib:${PYTHONPATH:-}" \
  python "${PKG}/lib/aggregate_results.py" --eval-root "${EVAL_ROOT}" \
  | tee "${OUT_DIR}/aggregate_stdout.json"

_copy_if_exists() {
  local src="$1" dst="$2"
  if [[ -e "$src" ]]; then
    mkdir -p "$(dirname "$dst")"
    cp -a "$src" "$dst"
  fi
}

echo ">>> archive ${EVAL_ROOT} → ${OUT_DIR}"
for item in plan_eval_report.json summary.json prepare_meta.json worldarena_eval_config.yaml; do
  _copy_if_exists "${EVAL_ROOT}/${item}" "${OUT_DIR}/${item}"
done
_copy_if_exists "${EVAL_ROOT}/results" "${OUT_DIR}/results"
_copy_if_exists "${EVAL_ROOT}/results_vlm" "${OUT_DIR}/results_vlm"
_copy_if_exists "${EVAL_ROOT}/logs_vlm" "${OUT_DIR}/logs_vlm"

python3 << PY
import json
from datetime import datetime
from pathlib import Path

out = Path("${OUT_DIR}")
src = Path("${EVAL_ROOT}")
meta = {
    "model": "${MODEL_NAME}",
    "timestamp": "${TS}",
    "archived_at": datetime.now().isoformat(timespec="seconds"),
    "source_eval_root": str(src),
    "output_dir": str(out),
}
report = out / "plan_eval_report.json"
if report.is_file():
    data = json.loads(report.read_text(encoding="utf-8"))
    meta["aggregate"] = data.get("metrics", {}).get("aggregate", {})
    meta["leaderboard_display"] = data.get("metrics", {}).get("leaderboard_display", {})
(out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({
    "output_dir": str(out),
    "plan_eval_report": str(out / "plan_eval_report.json"),
    "aggregate": meta.get("aggregate", {}),
    "leaderboard_display": meta.get("leaderboard_display", {}),
}, ensure_ascii=False, indent=2))
PY

if [[ "${COMPARE_OFFICIAL}" == "1" ]]; then
  echo ">>> compare vs official wow_EWMScore (optional)"
  PYTHONPATH="${PKG}/lib:${PYTHONPATH:-}" \
    python "${PKG}/lib/compare_official.py" \
    --report "${OUT_DIR}/plan_eval_report.json" \
    --out "${OUT_DIR}/compare_official_wow.json"
fi

echo ">>> Done: ${OUT_DIR}"
echo ">>> 11-dim report: ${EVAL_ROOT}/plan_eval_report.json"
echo ">>> archived copy: ${OUT_DIR}/plan_eval_report.json"
