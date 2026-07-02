#!/usr/bin/env bash
# shellcheck shell=bash
# 公共路径与 conda 激活
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATHS_YAML="${PKG_ROOT}/config/paths.yaml"
LIB="${PKG_ROOT}/lib"

yaml_get() {
  python3 -c "
import yaml, sys
cfg = yaml.safe_load(open('${PATHS_YAML}'))
node = cfg
for part in sys.argv[1].split('.'):
    node = node[part]
print(node)
" "$1"
}

UPSTREAM="$(yaml_get upstream_root)"
CONDA_BASE="$(yaml_get conda.base)"

# 相对路径按工程根目录 PKG_ROOT 解析
resolve_pkg_path() {
  local p="$1"
  if [[ "$p" != /* ]]; then
    p="${PKG_ROOT}/${p}"
  fi
  echo "$p"
}

# 从 paths.yaml run.* 加载默认参数；环境变量非空时优先于 yaml
load_run_defaults() {
  VIDEO_DIR="${VIDEO_DIR:-$(yaml_get run.video_dir)}"
  EVAL_ROOT="${EVAL_ROOT:-$(yaml_get run.eval_root)}"
  MODEL_NAME="${MODEL_NAME:-$(yaml_get run.model_name)}"
  GPU_EVAL="${GPU_EVAL:-$(yaml_get run.gpu_eval)}"
  GPU_VLM="${GPU_VLM:-$(yaml_get run.gpu_vlm)}"
  EPISODES="${EPISODES:-$(yaml_get run.episodes)}"
  VIDEO_DIR="$(resolve_pkg_path "$VIDEO_DIR")"
  EVAL_ROOT="$(resolve_pkg_path "$EVAL_ROOT")"
}

load_smoke_defaults() {
  load_run_defaults
  EVAL_ROOT="${EVAL_ROOT_SMOKE:-$(yaml_get run.smoke_eval_root)}"
  EPISODES="${EPISODES_SMOKE:-$(yaml_get run.smoke_episodes)}"
  EVAL_ROOT="$(resolve_pkg_path "$EVAL_ROOT")"
}

# finalize 未传 --eval-root 时使用 yaml 中的 run.eval_root
default_eval_root_from_yaml() {
  resolve_pkg_path "$(yaml_get run.eval_root)"
}

default_model_name_from_yaml() {
  yaml_get run.model_name
}

conda_activate() {
  local env_name="$1"
  # shellcheck source=/dev/null
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  conda activate "${env_name}"
}

require_eval_root() {
  if [[ -z "${EVAL_ROOT:-}" ]]; then
    echo "Usage: $0 --eval-root <path> [--gpu N]"
    exit 1
  fi
  EVAL_ROOT="$(cd "$EVAL_ROOT" && pwd)"
  EVAL_CFG="${EVAL_ROOT}/worldarena_eval_config.yaml"
  if [[ ! -f "$EVAL_CFG" ]]; then
    echo "Missing $EVAL_CFG — run: python lib/prepare_eval.py ..."
    exit 1
  fi
}

metrics_csv() {
  local yaml_file="$1"
  local key="$2"
  python3 -c "
import yaml
m = yaml.safe_load(open('${yaml_file}'))
items = m['evaluate_py']['${key}']
print(','.join(items))
"
}
