# WorldArena Metrics 使用文档

本文档说明如何在 `worldarena_metrics` 工程上完成 WorldArena 视频质量评测，从环境准备、数据输入、一键/分步运行，到 **11 维结果报告**解读与排错。

**最终交付物：** `${EVAL_ROOT}/plan_eval_report.json`（11 维 aggregate + 逐 episode 明细）。

工程根目录默认：

```text
/cpfs01/lxy_workspace/nvme/worldarena_metrics
```

概览与指标表见 [README.md](../README.md)；VLM 官方对齐细节见 [OFFICIAL_ALIGN.md](OFFICIAL_ALIGN.md)。

---

## 1. 工程能做什么

| 能力 | 说明 |
|------|------|
| **no_gt 11 维（主目标）** | 8×`evaluate.py` + 3×`VLM_judge.py` → `plan_eval_report.json` |
| **with_gt 4 维（可选）** | trajectory / depth / semantic / jepa，需 GT |
| **未实现** | `action_following`（需 3 路变体视频） |

本仓库**不实现**指标算法，只负责：

- 把 mp4 整理成官方 `evaluate.py` 能吃的目录结构
- 调度 GPU 跑分
- **汇总 11 维结果并生成报告**

真正算分在 `upstream/`（软链 → `WorldArena_eval/video_quality`）。

---

## 2. 前置条件

### 2.1 硬件与系统

- Linux + NVIDIA GPU（建议 evaluate 与 VLM 各 1 张卡）
- 1000 集全量 no_gt：evaluate 约 7–8 h（单卡顺序 8 维）+ VLM 约 1–1.5 h

### 2.2 Conda 环境

`config/paths.yaml` 中 no_gt / vlm / jepa 均指向 **`worldmodel`**：

```yaml
conda:
  base: /cpfs01/lxy_workspace/miniconda3
  no_gt: worldmodel
  vlm: worldmodel
  jepa: worldmodel
```

需已安装 evaluate 依赖（CLIP、RAFT、DINO、MUSIQ、SEA-RAFT、VFIMamba 等）。精简依赖可参考 `upstream/requirements_no_gt_subset.txt`（本地文件）。

### 2.3 VLM 模型（首次）

```bash
cd /cpfs01/lxy_workspace/nvme/worldarena_metrics
bash scripts/setup_qwen3_vlm.sh      # transformers>=4.57, qwen-vl-utils
bash scripts/download_qwen3_vlm.sh   # Qwen3-VL-8B-Instruct → models/
```

权重路径写在 `config/paths.yaml` 的 `vlm_model`。

### 2.4 官方 Track_1 数据集

用于 `first_frame/` 与 `instructions/`：

```text
/cpfs01/lxy_workspace/nvme/worldmodel/WorldArena_Robotwin2.0/WorldArena_Track_1_dataset
```

`config/paths.yaml` → `official_dataset_root`。

### 2.5 生成视频输入

| 要求 | 说明 |
|------|------|
| 命名 | `episode1.mp4` … `episode1000.mp4`（也支持 `fixed_scene_task_episode{N}.mp4`） |
| 数量 | 与 `--episodes` 范围一致，缺失集会被跳过并警告 |
| 分辨率 | **建议统一 640×480**，混分辨率可能影响 VLM 等维度稳定性 |
| 目录 | 通过环境变量 `VIDEO_DIR` 传入，或在 **`config/paths.yaml` → `run.video_dir`** 配置 |

---

## 3. 配置说明（`config/paths.yaml`）

### 3.1 本次评测参数（`run.*`）— 改这里即可跑新任务

| 键 | 说明 | 示例 |
|----|------|------|
| `run.video_dir` | 输入 mp4 目录（`episode{N}.mp4`） | LXY2 提交包路径 |
| `run.eval_root` | 输出/报告目录（可相对工程根） | `output/lxy2_worldmodel_repro` |
| `run.model_name` | VLM 结果子目录名 | `lxy2_worldmodel` |
| `run.gpu_eval` | evaluate 8 维 GPU | `0` |
| `run.gpu_vlm` | VLM 3 维 GPU | `7` |
| `run.episodes` | episode 范围 | `"1-1000"` |
| `run.smoke_eval_root` | 冒烟测试输出目录 | `output/wow_gen_smoke` |
| `run.smoke_episodes` | 冒烟 episode 范围 | `"1-2"` |

配置好后直接运行：

```bash
bash scripts/run_official_repro_no_gt.sh
```

**环境变量仍可临时覆盖 yaml**（优先级高于配置文件）：

```bash
VIDEO_DIR=/other/mp4 EVAL_ROOT=output/other_run bash scripts/run_official_repro_no_gt.sh
```

### 3.2 机器级路径

| 键 | 含义 |
|----|------|
| `upstream_root` | 官方 `video_quality/` 路径 |
| `models_root` | CLIP、RAFT、DINO 等权重根目录 |
| `official_dataset_root` | Track_1 数据集 |
| `vlm_model` | Qwen3-VL-8B-Instruct 本地路径 |
| `run.skip_sam3_no_gt` | `true` 时 no_gt 跳过 SAM3 |
| `run.target_size` | 帧缩放目标 `[640, 480]` |

修改配置后无需改代码，脚本通过 `scripts/common.sh` 的 `load_run_defaults` 读取。

---

## 4. 推荐流程：11 维 no_gt 一键评测

### 4.1 命令

编辑 [`config/paths.yaml`](config/paths.yaml) 中的 `run.*` 后：

```bash
cd /cpfs01/lxy_workspace/nvme/worldarena_metrics
bash scripts/run_official_repro_no_gt.sh
```

或临时覆盖（环境变量优先于 yaml）：

```bash
VIDEO_DIR=/path/to/your/mp4 \
EVAL_ROOT=output/my_run \
MODEL_NAME=my_model \
GPU_EVAL=0 GPU_VLM=7 \
bash scripts/run_official_repro_no_gt.sh
```

### 4.2 内部 5 步

| 步骤 | 代码 | 产出 |
|:----:|------|------|
| 1 | `lib/prepare_eval.py` | `summary.json`、`data/`、`worldarena_eval_config.yaml` |
| 2 | `lib/patch_summary_official.py` | 更新 prompt、`gen_symlinks_official/` |
| 3 | `no_gt/run_evaluate.sh` ∥ `no_gt/run_vlm.sh` | `results/`、`results_vlm/` |
| 4 | 复制 VLM json | `*_official_intern.json` |
| 5 | `scripts/finalize_eval_output.sh` | **`plan_eval_report.json`（11 维报告）**、归档 |

日志：`logs/repro_no_gt_YYYYMMDD_HHMMSS.log`。

### 4.3 tmux 后台长跑

```bash
VIDEO_DIR=... EVAL_ROOT=... GPU_EVAL=0 GPU_VLM=7 \
bash scripts/run_tmux_repro_no_gt.sh

# 附着会话
bash scripts/run_tmux_repro_no_gt.sh attach

# 看日志
tail -f logs/repro_no_gt_*.log
```

### 4.4 配置与环境变量

| 变量 | yaml 键 | 说明 |
|------|---------|------|
| `VIDEO_DIR` | `run.video_dir` | 生成 mp4 目录 |
| `EVAL_ROOT` | `run.eval_root` | 本次评测工作目录 |
| `MODEL_NAME` | `run.model_name` | VLM 输出子目录名 |
| `GPU_EVAL` | `run.gpu_eval` | evaluate 8 维 GPU |
| `GPU_VLM` | `run.gpu_vlm` | VLM 3 维 GPU |
| `EPISODES` | `run.episodes` | episode 范围 |

环境变量非空时**覆盖** `config/paths.yaml` 中的默认值。

---

## 5. 分步手动运行

与一键脚本等价，便于单步调试或从中途恢复。

### 5.1 准备数据

```bash
python lib/prepare_eval.py \
  --video-dir "${VIDEO_DIR}" \
  --dataset-root /cpfs01/lxy_workspace/nvme/worldmodel/WorldArena_Robotwin2.0/WorldArena_Track_1_dataset \
  --out-dir "${EVAL_ROOT}" \
  --episodes "1-1000" \
  --gt-stub-only
```

- `--gt-stub-only`：no_gt 必加（无真实 GT mp4 时用占位路径）
- `--skip-preprocess`：跳过抽帧（已有 `data/` 时复用）
- `--episodes "1-10"` 或 `"1,5,10"`：子集评测

准备完成后目录结构：

```text
${EVAL_ROOT}/
├── summary.json
├── prepare_meta.json
├── worldarena_eval_config.yaml
├── gen_symlinks/              # fixed_scene_task_episode{N}.mp4 软链
├── gen_symlinks_official/     # patch 后：episode{N}.mp4 软链（VLM 用）
└── data/
    ├── generated_dataset/     # 抽帧 → evaluate 输入
    └── gt_dataset/            # prompt + stub GT
```

### 5.2 官方对齐

```bash
python lib/patch_summary_official.py \
  --eval-root "${EVAL_ROOT}" \
  --official-root /cpfs01/lxy_workspace/nvme/worldmodel/WorldArena_Robotwin2.0/WorldArena_Track_1_dataset \
  --video-dir "${VIDEO_DIR}"
```

### 5.3 跑 evaluate（8 维）

```bash
bash no_gt/run_evaluate.sh --eval-root "${EVAL_ROOT}" --gpu 0 --8-dims
```

| 维度 | 模型 |
|------|------|
| aesthetic_quality | CLIP + aesthetic head |
| image_quality | MUSIQ |
| subject_consistency | DINO + RAFT |
| background_consistency | CLIP + RAFT |
| dynamic_degree | RAFT |
| flow_score | RAFT |
| photometric_smoothness | SEA-RAFT |
| motion_smoothness | VFIMamba |

不加 `--8-dims` 时默认 7 维（不含 motion）。

### 5.4 跑 VLM（3 维）

```bash
bash no_gt/run_vlm.sh \
  --eval-root "${EVAL_ROOT}" \
  --gpu 7 \
  --model-name my_model
```

- 读 `gen_symlinks_official/episode{N}.mp4`
- 模型：Qwen3-VL-8B，16 帧，分数 /5 归一化到 [0,1]
- 输出：`results_vlm/my_model/my_model_summary_val_all_intern.json`

可与 evaluate **并行**（不同 GPU）。

### 5.5 汇总与对比

```bash
# 确保 VLM 官方命名副本存在（一键脚本会自动 cp）
cp -f "${EVAL_ROOT}/results_vlm/my_model/my_model_summary_val_all_intern.json" \
      "${EVAL_ROOT}/results_vlm/my_model/my_model_summary_val_all_official_intern.json"

bash scripts/finalize_eval_output.sh \
  --eval-root "${EVAL_ROOT}" \
  --model-name my_model
```

---

## 6. 最终输出：11 维报告

### 6.1 主报告文件

评测完成后，**唯一需要的最终结果**是：

```text
${EVAL_ROOT}/plan_eval_report.json
```

`finalize` 同时会在 `output/wow_gen_YYYYMMDD_HHMMSS/` 留一份归档副本。

### 6.2 报告结构

| 字段 | 含义 |
|------|------|
| `metrics.leaderboard_display` | 11 维 **0–100 显示分**（推荐直接读这个） |
| `metrics.aggregate` | 11 维 **0–1 归一化**均值 |
| `metrics.per_episode` | 每条 episode 的 11 维分数 |
| `no_gt` / `vlm` | 8 维 evaluate 与 3 维 VLM 的分块明细 |

**11 维列表：**

| evaluate（8） | VLM（3） |
|---------------|----------|
| aesthetic_quality, image_quality, subject_consistency, background_consistency, dynamic_degree, flow_score, photometric_consistency, motion_smoothness | interaction_quality, perspectivity, instruction_following |

### 6.3 中间文件（调试/复用）

| 文件 | 何时生成 | 内容 |
|------|----------|------|
| `results/generated_full_info.json` | evaluate 过程中 | 仅反映**当前维** |
| `results/generated_results.json` | **8 维全部完成**后 | evaluate 原始结果 |
| `results_vlm/.../..._official_intern.json` | VLM 完成后 | 3 维逐视频 |

### 6.4 读取 11 维分数

```bash
python3 -c "
import json
p='output/my_run/plan_eval_report.json'
d=json.load(open(p))
print('=== 11-dim leaderboard (0-100) ===')
for k,v in d['metrics']['leaderboard_display'].items():
    print(f'{k:30s} {v:.2f}')
"
```

归一化分（0–1）：`metrics.aggregate`。

### 6.5 归档目录

```text
output/wow_gen_YYYYMMDD_HHMMSS/
├── plan_eval_report.json    ← 11 维报告副本
├── run_meta.json            ← aggregate + leaderboard 摘要
├── results/
└── results_vlm/
```

### 6.6 （可选）与官方 Wow 榜对比

默认**不再**生成对比文件。若仍需：

```bash
bash scripts/finalize_eval_output.sh \
  --eval-root output/my_run \
  --model-name my_model \
  --compare-official
```

会额外写出 `compare_official_wow.json`。

---

## 7. 使用场景示例

### 7.1 官方提交包全量评测（1000×640×480）

```bash
VIDEO_DIR=/cpfs01/lxy_workspace/nvme/worldmodel/Gen/LXY2_WorldModel_eval/LXY2_WorldModel_test \
EVAL_ROOT=output/lxy2_worldmodel_repro \
MODEL_NAME=lxy2_worldmodel \
GPU_EVAL=0 GPU_VLM=7 \
bash scripts/run_official_repro_no_gt.sh
```

完成后查看：`output/lxy2_worldmodel_repro/plan_eval_report.json`。

### 7.2 本地生成视频自评

```bash
VIDEO_DIR=/cpfs01/lxy_workspace/nvme/worldmodel/Gen/wow_gen \
EVAL_ROOT=output/wow_gen_run \
MODEL_NAME=wow_gen \
bash scripts/run_official_repro_no_gt.sh
```

注意：混分辨率目录可能影响部分维度稳定性，建议统一 640×480。

### 7.3 冒烟测试（2 条视频）

```bash
EVAL_ROOT=output/smoke VIDEO_DIR=... bash scripts/smoke_test_no_gt.sh
```

只跑 ep1–2，7 维 evaluate（无 motion）+ VLM，几分钟内验证通路。

### 7.4 evaluate 已跑完，只补 finalize

```bash
# 确认文件存在
ls output/my_run/results/generated_results.json

bash scripts/finalize_eval_output.sh \
  --eval-root output/my_run \
  --model-name my_model
```

若之前 finalize 报 `Missing generated_results.json`，说明 evaluate 尚未结束，需等待。

### 7.5 只重跑 VLM

若 evaluate 8 维结果已保留，可单独：

```bash
bash no_gt/run_vlm.sh --eval-root output/my_run --gpu 7 --model-name my_model
cp .../_intern.json .../_official_intern.json
bash scripts/finalize_eval_output.sh --eval-root output/my_run --model-name my_model
```

wow_gen 早期对齐也可用 `scripts/align_official_wow_gen.sh`（外部分片 VLM，场景专用）。

### 7.6 15 维完整 EWM（需 GT）

```bash
VIDEO_DIR=... EVAL_ROOT=output/full_15d \
bash scripts/run_official_repro.sh
```

额外跑：`with_gt/run_tracking.sh`、`with_gt/run_evaluate.sh`、`with_gt/run_jepa.sh`。  
`prepare_eval` **不要**加 `--gt-stub-only`。

---

## 8. 监控评测进度

### 8.1 日志

```bash
tail -f logs/repro_no_gt_*.log
```

### 8.2 进程与 GPU

```bash
ps aux | grep -E 'evaluate.py|VLM_judge'
nvidia-smi
```

### 8.3 evaluate 进度

跑 evaluate 时可用 strace 看 tqdm（将 `PID` 换成实际进程号）：

```bash
timeout 3 strace -p <PID> -e write -s 200 2>&1 | tail -3
```

`generated_full_info.json` 中的 `dimension` 字段表示**当前正在跑**的维度；`generated_results.json` 仅在 8 维全部结束后写入。

### 8.4 耗时参考（1000 集，单卡）

| 阶段 | 约耗时 |
|------|--------|
| prepare + 抽帧 | 10–20 min |
| evaluate 8 维 | 7–8 h |
| VLM 3 维 | 1–1.5 h |
| finalize | 数秒 |

evaluate 与 VLM 并行可节省总墙钟时间。

---

## 9. with_gt 四维（可选）

见 [with_gt/README.md](../with_gt/README.md)。

```bash
# 准备（无 --gt-stub-only）
python lib/prepare_eval.py --video-dir ... --dataset-root ... --out-dir output/gt_run

bash with_gt/run_tracking.sh --eval-root output/gt_run --gpu 0
bash with_gt/run_evaluate.sh --eval-root output/gt_run --gpu 0

bash with_gt/run_jepa.sh \
  --eval-root output/gt_run \
  --real-dir /path/to/gt_mp4 \
  --gen-dir /path/to/gen_mp4 \
  --gpu 0
```

| 维度 | 依赖 |
|------|------|
| trajectory_accuracy | SAM3 tracking + GT 轨迹 |
| depth_accuracy | GT 深度 |
| semantic_alignment | GT caption |
| jepa_similarity | 成对 GT/生成 mp4 |

---

## 10. scripts/ 脚本速查

| 脚本 | 何时用 |
|------|--------|
| `run_official_repro_no_gt.sh` | **默认**：11 维全量 |
| `run_tmux_repro_no_gt.sh` | 后台长跑 |
| `finalize_eval_output.sh` | 生成 **11 维报告** + 归档 |
| `smoke_test_no_gt.sh` | 2 条冒烟 |
| `setup_qwen3_vlm.sh` / `download_qwen3_vlm.sh` | 首次环境 |
| `run_official_repro.sh` | 15 维（要 GT） |
| `align_official_wow_gen.sh` | 仅 wow_gen VLM 重评 |
| `retry_official_vlm.sh` | VLM OOM 补跑 |
| `run_wow_gen_no_gt.sh` | legacy，不推荐使用 |

---

## 11. 常见问题

### Q1：`generated_results.json` 一直不存在？

8 维 evaluate 必须**全部跑完**才写文件。中途只能看 `generated_full_info.json` 或 strace 进度条。

### Q2：finalize 报 `Missing generated_results.json`？

evaluate 未结束就执行了 finalize。等 evaluate 完成后再跑 `finalize_eval_output.sh`。

### Q3：`EADDRINUSE port 29500`？

```bash
MASTER_PORT=29613 WORLD_SIZE=1 bash no_gt/run_evaluate.sh --eval-root ... --gpu 0 --8-dims
```

### Q4：VLM OOM？

- 减少并发；或使用 `scripts/retry_official_vlm.sh`（640×480 + 16 帧降级）
- 设置 `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

### Q5：分数异常或维度过低？

检查：视频分辨率是否统一、`patch_summary_official.py` 是否执行、VLM 权重是否为 Qwen3-VL-8B、`gen_symlinks_official/` 是否为 `episode{N}.mp4`。

### Q6：`upstream/run_*.sh` 能用吗？

那是官方原始入口，**本仓库流水线不调用**。请用 `scripts/` + `no_gt/` + `lib/`。

### Q7：路径 `/cpfs01/...` 和 `/data/nvme3n1/lxy/...`？

本机为同一挂载，可互换；`worldarena_eval_config.yaml` 里可能显示 nvme3n1 路径。

---

## 12. 流水线示意图

```mermaid
flowchart TB
  IN["VIDEO_DIR<br/>episode1..1000.mp4"] --> PREP["prepare_eval.py"]
  PREP --> PATCH["patch_summary_official.py"]
  PATCH --> EV["no_gt/run_evaluate.sh<br/>8 dims"]
  PATCH --> VLM["no_gt/run_vlm.sh<br/>3 dims"]
  EV --> AGG["aggregate_results.py"]
  VLM --> AGG
  AGG --> RPT["plan_eval_report.json<br/>11-dim final report"]
```

---

## 13. 相关文档

- [README.md](../README.md) — 工程概览与指标表
- [OFFICIAL_ALIGN.md](OFFICIAL_ALIGN.md) — VLM 官方对齐
- [no_gt/README.md](../no_gt/README.md) — 无 GT 指标说明
- [with_gt/README.md](../with_gt/README.md) — 有 GT 指标说明
