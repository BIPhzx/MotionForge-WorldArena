# WorldArena 官方对齐评测指南

将本地 `wow_gen` 的 VLM 三维指标对齐 [WorldArena 官方](https://github.com/tsinghua-fib-lab/WorldArena) 配置。

## 对齐项

| 项目 | 官方 | 本地对齐后 |
|------|------|-----------|
| Prompt | `video_quality/VLM_judge.py` → `build_multi_metric_prompt()` | `lib/official_vlm_prompt.py` |
| 指令 | WorldArena Track_1 `instructions/` | `lib/patch_summary_official.py` |
| 视频命名 | `episode{N}.mp4` | `gen_symlinks_official/` |
| VLM 模型 | Qwen3-VL-8B-Instruct | 见下方下载路径 |
| 帧采样 | 16 帧原分辨率 | 默认 16 帧，OOM 补跑可 640×480 |

## 路径一览

| 用途 | 路径 |
|------|------|
| 工程根目录 | `/cpfs01/lxy_workspace/nvme/worldarena_metrics` |
| 配置文件 | `config/paths.yaml` |
| 官方 Track_1 数据集 | `/cpfs01/lxy_workspace/nvme/worldmodel/WorldArena_Robotwin2.0/WorldArena_Track_1_dataset` |
| **Qwen3-VL 权重（下载目标）** | `/cpfs01/lxy_workspace/nvme/worldmodel/models/Qwen3-VL-8B-Instruct` |
| wow_gen 视频 | `/cpfs01/lxy_workspace/nvme/worldmodel/Gen/wow_gen` |
| 评测输出 | `output/wow_gen/` |
| 官方 VLM 结果 | `output/wow_gen/results_vlm/wow_gen/wow_gen_summary_val_all_official_intern.json` |
| 汇总报告 | `output/wow_gen/plan_eval_report.json` |

## 一键执行

```bash
cd /cpfs01/lxy_workspace/nvme/worldarena_metrics

# 1. 安装 Qwen3 依赖（transformers>=4.57）
bash scripts/setup_qwen3_vlm.sh

# 2. 下载 Qwen3-VL-8B-Instruct 到本地（ModelScope / hf-mirror 自动切换）
bash scripts/download_qwen3_vlm.sh

# 3. 官方对齐 VLM 全量重跑（GPU2/3 数据并行，每卡单进程）
GPU_A=2 GPU_B=3 bash scripts/align_official_wow_gen.sh

# 4. 若有 OOM 失败项，补跑（16 帧 + 640×480）
GPU_A=2 GPU_B=3 bash scripts/retry_official_vlm.sh
```

## 手动下载（可选）

### ModelScope（推荐，国内）

```bash
pip install modelscope
modelscope download --model Qwen/Qwen3-VL-8B-Instruct \
  --local_dir /cpfs01/lxy_workspace/nvme/worldmodel/models/Qwen3-VL-8B-Instruct
```

### HuggingFace 镜像

```bash
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct \
  --local-dir /cpfs01/lxy_workspace/nvme/worldmodel/models/Qwen3-VL-8B-Instruct
```

### 官方源

- HuggingFace: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
- ModelScope: https://modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct

下载完成后在 `config/paths.yaml` 设置：

```yaml
vlm_model: /cpfs01/lxy_workspace/nvme/worldmodel/models/Qwen3-VL-8B-Instruct
```

## 依赖版本

| 包 | 版本 |
|----|------|
| transformers | >= 4.57.0 |
| huggingface-hub | >= 0.34.0, < 1.0 |
| qwen-vl-utils | == 0.0.14 |
| conda 环境 | `worldmodel`（见 paths.yaml） |

**离线环境**（模型已下载到本地后）需设置：

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

`align_official_wow_gen.sh` 已自动设置上述变量。

## 日志

```bash
tail -f output/wow_gen/logs_vlm/align_official_main.log
tail -f output/wow_gen/logs_vlm/vlm_official_gpu2.log
tail -f output/wow_gen/logs_vlm/vlm_official_gpu3.log
tail -f output/wow_gen/logs_vlm/retry_official_main.log
```

## 参考

- 官方仓库: https://github.com/tsinghua-fib-lab/WorldArena
- 官方 VLM 脚本: `video_quality/VLM_judge.py`
- 论文: https://arxiv.org/abs/2602.08971
