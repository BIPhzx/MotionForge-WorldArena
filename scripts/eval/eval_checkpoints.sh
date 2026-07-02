#!/usr/bin/env bash
# Sweep stage-1 LoRA checkpoints against the raw-Wan2.2 motion red line.
#
# For each ckpt in CKPT_DIR: generate val videos, score Flow/Dynamic
# (motionforge.eval.run_motion), compare to a SAME-SUBSET raw (no-LoRA) baseline,
# then print a per-step table — so you can see where motion starts to collapse
# and pick the best checkpoint.
#
# Usage:
#   bash scripts/eval/eval_checkpoints.sh [ckpt_dir] [val_dataset_dir]
#
# Env knobs:
#   GPUS=4,5,6,7     GPUs to use (default: all visible). Pick free cards if a
#                    training run is still occupying others.
#   MAX_EP=24        episodes per ckpt — a subset for a fast signal ("" = all 250)
#   RUN_ID=ckpt_sweep   output dir: outputs/eval/<RUN_ID>/
#   CFG=5.0 SHIFT=5.0 SEED=1   generation knobs (keep = the submission defaults)
#   SMOOTH=0         1 to also score Motion Smoothness (needs mamba_ssm; else NaN)
#   EVAL_RAW=1       1 = (re)generate the same-subset raw baseline first
#   TOL=0.0          red-line fractional slack
#   PORT=29555       accelerate port (≠ 29500 so it won't clash with training)
set -uo pipefail   # NOT -e: run_motion exits 1 when the red line trips — we record it

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

CKPT_DIR="${1:-ckpt/stage1}"
VAL_DIR="${2:-data/robotwin_clean50/val_infer}"
RUN_ID="${RUN_ID:-ckpt_sweep}"
OUT="outputs/eval/${RUN_ID}"
MAX_EP="${MAX_EP:-24}"
CFG="${CFG:-5.0}"; SHIFT="${SHIFT:-5.0}"; SEED="${SEED:-1}"
SMOOTH="${SMOOTH:-0}"; EVAL_RAW="${EVAL_RAW:-1}"; TOL="${TOL:-0.0}"
PORT="${PORT:-29555}"
BASELINE_JSON="${OUT}/baseline.json"

[[ -n "${GPUS:-}" ]] && export CUDA_VISIBLE_DEVICES="${GPUS}"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  N=$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | grep -c .)
else
  N=$(nvidia-smi -L | wc -l)
fi

SMOOTH_FLAG="--no-smoothness"; [[ "${SMOOTH}" == "1" ]] && SMOOTH_FLAG=""
MAXEP_FLAG="";  [[ -n "${MAX_EP}" ]] && MAXEP_FLAG="--max_episodes ${MAX_EP}"
mkdir -p "${OUT}"

echo "========== eval_checkpoints =========="
echo "  ckpt_dir : ${CKPT_DIR}"
echo "  val_dir  : ${VAL_DIR}   (max_episodes=${MAX_EP:-all})"
echo "  GPUs     : ${N} (${CUDA_VISIBLE_DEVICES:-auto})   port=${PORT}"
echo "  out      : ${OUT}"
echo "======================================"

# $1 = run name, $2 = extra generate flags (e.g. "--lora_path <ckpt>")
gen() {
  accelerate launch --num_processes "${N}" --num_machines 1 --main_process_port "${PORT}" \
    --module motionforge.infer.generate \
    --test_dataset_dir "${VAL_DIR}" --output_dir "${OUT}/$1" --model_name "$1" \
    --local_model_path models \
    --num_output_frames 121 --size 640 480 \
    --cfg_scale "${CFG}" --sigma_shift "${SHIFT}" --seed "${SEED}" \
    ${MAXEP_FLAG} $2
}

# $1 = run name, $2 = extra run_motion flags (e.g. "--baseline <json>" / "--save-baseline <json>")
score() {
  accelerate launch --num_processes "${N}" --main_process_port "${PORT}" \
    -m motionforge.eval.run_motion \
    --videos "${OUT}/$1/$1_test" --out "${OUT}/$1.json" ${SMOOTH_FLAG} --tol "${TOL}" $2 || true
}

# 1) same-subset raw baseline (no LoRA) — apples-to-apples gate
if [[ "${EVAL_RAW}" == "1" || ! -f "${BASELINE_JSON}" ]]; then
  echo ">>> RAW baseline (no LoRA)"
  gen "raw" ""
  score "raw" "--save-baseline ${BASELINE_JSON}"
fi

# 2) each checkpoint, oldest→newest
shopt -s nullglob
mapfile -t CKPTS < <(ls "${CKPT_DIR}"/step-*.safetensors "${CKPT_DIR}"/epoch-*.safetensors 2>/dev/null \
                     | sort -t- -k2 -n)
if [[ ${#CKPTS[@]} -eq 0 ]]; then
  echo "No checkpoints (step-*/epoch-*.safetensors) in ${CKPT_DIR}."; exit 1
fi
for ckpt in "${CKPTS[@]}"; do
  name="$(basename "${ckpt}" .safetensors)"
  echo ">>> ${name}"
  gen "${name}" "--lora_path ${ckpt}"
  score "${name}" "--baseline ${BASELINE_JSON}"
done

# 3) summary table → stdout + outputs/eval/<RUN_ID>/summary.txt
python - "${OUT}" "${BASELINE_JSON}" <<'PY' | tee "${OUT}/summary.txt"
import json, glob, os, sys
out, base_path = sys.argv[1], sys.argv[2]
def agg(p):
    d = json.load(open(p)); return d.get("aggregate", d)
base = agg(base_path) if os.path.exists(base_path) else {}
bf, bd = base.get("flow_score"), base.get("dynamic_degree")
print(f"\n{'ckpt':<14}{'flow':>9}{'Δflow%':>9}{'dynamic':>10}{'Δdyn%':>9}  verdict")
print("-" * 64)
def row(name, a):
    f, dyn = a.get("flow_score"), a.get("dynamic_degree")
    if f is None or dyn is None:
        print(f"{name:<14}{'?':>9}{'':>9}{'?':>10}{'':>9}  (no score)"); return
    df = (f - bf) / bf * 100 if bf else 0.0
    dd = (dyn - bd) / bd * 100 if bd else 0.0
    ok = bf is not None and bd is not None and f >= bf and dyn >= bd
    print(f"{name:<14}{f:>9.3f}{df:>+9.1f}{dyn:>10.3f}{dd:>+9.1f}  {'PASS' if ok else 'BELOW BASELINE'}")
if bf is not None:
    print(f"{'raw(base)':<14}{bf:>9.3f}{0.0:>+9.1f}{bd:>10.3f}{0.0:>+9.1f}  --")
jsons = glob.glob(os.path.join(out, "step-*.json")) + glob.glob(os.path.join(out, "epoch-*.json"))
def stepnum(p):
    return int("".join(c for c in os.path.basename(p) if c.isdigit()) or 0)
for jp in sorted(jsons, key=stepnum):
    row(os.path.basename(jp)[:-5], agg(jp))
print("\nRed line: keep flow & dynamic >= raw baseline. Pick the LATEST PASS")
print("(most domain adaptation) before either metric drops below baseline.")
PY
echo ""
echo "Done. Videos + per-ckpt JSON under ${OUT}/ ; table at ${OUT}/summary.txt"
