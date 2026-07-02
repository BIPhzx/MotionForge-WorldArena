#!/usr/bin/env bash
# 安装官方 Qwen3-VL 评测依赖（transformers>=4.57）
set -euo pipefail

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "${PKG}/scripts/common.sh"

VLM_ENV="$(yaml_get conda.vlm)"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda_activate "${VLM_ENV}"

echo ">>> env: ${CONDA_PREFIX}"
echo ">>> installing transformers>=4.57.0 qwen-vl-utils ..."
pip install "transformers>=4.57.0" "huggingface-hub>=0.34.0,<1.0" "qwen-vl-utils==0.0.14" packaging

python -c "
import transformers
from transformers import Qwen3VLForConditionalGeneration
print('transformers', transformers.__version__)
print('Qwen3VLForConditionalGeneration OK')
"

VLM_MODEL="$(yaml_get vlm_model)"
echo ">>> vlm_model config: ${VLM_MODEL}"
echo ">>> 若本地无权重，首次运行会自动从 HuggingFace 下载 Qwen3-VL-8B-Instruct"
