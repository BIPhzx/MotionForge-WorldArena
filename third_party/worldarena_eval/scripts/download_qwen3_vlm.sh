#!/usr/bin/env bash
# 下载官方 VLM 权重 Qwen3-VL-8B-Instruct 到本地 models 目录
set -euo pipefail

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "${PKG}/scripts/common.sh"

MODELS_ROOT="$(yaml_get models_root)"
LOCAL_DIR="${MODELS_ROOT}/Qwen3-VL-8B-Instruct"
HF_REPO="Qwen/Qwen3-VL-8B-Instruct"
MS_REPO="Qwen/Qwen3-VL-8B-Instruct"

VLM_ENV="$(yaml_get conda.vlm)"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda_activate "${VLM_ENV}"

mkdir -p "${LOCAL_DIR}"

if [[ -f "${LOCAL_DIR}/config.json" ]]; then
  echo ">>> already exists: ${LOCAL_DIR}"
  exit 0
fi

pip install -q modelscope huggingface_hub 2>/dev/null || pip install modelscope huggingface_hub

echo ">>> downloading Qwen3-VL-8B-Instruct → ${LOCAL_DIR}"

python3 << PY
import os
from pathlib import Path

local = Path("${LOCAL_DIR}")
repo = "${HF_REPO}"

def ok(p: Path) -> bool:
    return (p / "config.json").is_file()

# 1) ModelScope（国内镜像，优先）
try:
    from modelscope import snapshot_download
    d = snapshot_download("${MS_REPO}", local_dir=str(local))
    if ok(local):
        print("modelscope OK:", d)
        raise SystemExit(0)
except Exception as e:
    print("modelscope failed:", e)

# 2) HuggingFace + hf-mirror
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
try:
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo, local_dir=str(local))
    if ok(local):
        print("hf-mirror OK:", local)
        raise SystemExit(0)
except Exception as e:
    print("hf-mirror failed:", e)

# 3) 直连 HuggingFace
os.environ.pop("HF_ENDPOINT", None)
from huggingface_hub import snapshot_download
snapshot_download(repo_id=repo, local_dir=str(local))
if not ok(local):
    raise SystemExit(f"download incomplete: {local}")
print("huggingface OK:", local)
PY

# 写回 paths.yaml
python3 << PY
import yaml
from pathlib import Path
p = Path("${PKG}/config/paths.yaml")
cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
cfg["vlm_model"] = "${LOCAL_DIR}"
p.write_text(yaml.dump(cfg, default_flow_style=False, allow_unicode=True), encoding="utf-8")
print("paths.yaml vlm_model ->", "${LOCAL_DIR}")
PY

echo ">>> Done: ${LOCAL_DIR}"
