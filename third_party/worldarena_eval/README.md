# WorldArena Metrics Repro

复现 [WorldArena](https://github.com/tsinghua-fib-lab/WorldArena) 官方 **视频质量**指标（论文 [arXiv:2602.08971](https://arxiv.org/abs/2602.08971) §3.1 / Appendix A），**输出 11 维 no_gt 评测报告**（`plan_eval_report.json`）。

本仓库是**编排层**：数据准备、脚本调度、结果汇总、官方对齐。指标算法在官方 `upstream/`（软链到 `WorldArena_eval/video_quality`），不在本仓库实现。

本仓库**不实现** `action_following`（需 3 路变体 prompt 视频）；其余 15 项可按 no_gt / with_gt 拆分运行。

**详细使用说明**见 [docs/USAGE.md](docs/USAGE.md)。

---

## 架构

```
输入: VIDEO_DIR/episode{1..1000}.mp4
         │
         ▼
  lib/prepare_eval.py          ← 扫视频、写 summary、抽帧
  lib/patch_summary_official.py ← 对齐官方 Track_1 指令
         │
    ┌────┴────┐
    ▼         ▼
no_gt/     no_gt/
run_evaluate  run_vlm
    │         │
    ▼         ▼
upstream/   upstream/
evaluate.py VLM_judge.py      ← 官方算分（WorldArena/ 包）
    │         │
    └────┬────┘
         ▼
  lib/aggregate_results.py    → plan_eval_report.json（11 维最终报告）
```

| 目录 | 职责 |
|------|------|
| [`lib/`](lib/) | 数据准备、配置生成、**11 维报告汇总** |
| [`no_gt/`](no_gt/) | 11 维无 GT 评测入口（8×evaluate + 3×VLM） |
| [`with_gt/`](with_gt/) | 需 GT 的 4 维 EWM + JEPA |
| [`scripts/`](scripts/) | 一键流水线、tmux 后台、环境安装 |
| [`upstream/`](upstream/) | 官方 WorldArena `video_quality/`（软链，非本仓库代码） |
| [`config/paths.yaml`](config/paths.yaml) | conda、模型权重、数据集、upstream 路径 |

---

## 快速开始（推荐：11 维 no_gt 一键）

### 0. 环境（首次）

```bash
cd /cpfs01/lxy_workspace/nvme/worldarena_metrics

# 1. 编辑 config/paths.yaml → run.video_dir / run.eval_root / run.model_name 等
# 2. VLM 依赖 + 权重（首次）
bash scripts/setup_qwen3_vlm.sh
bash scripts/download_qwen3_vlm.sh
```

conda 环境默认均为 `worldmodel`（见 `config/paths.yaml`）。

### 1. 全量评测

在 [`config/paths.yaml`](config/paths.yaml) 配置 `run.video_dir`、`run.eval_root` 等后：

```bash
bash scripts/run_official_repro_no_gt.sh
```

视频目录需含 `episode1.mp4` … `episode1000.mp4`，建议统一 **640×480**。

环境变量可临时覆盖 yaml，例如：

```bash
VIDEO_DIR=/path/to/your/mp4 EVAL_ROOT=output/my_run bash scripts/run_official_repro_no_gt.sh
```

流水线 5 步：`prepare_eval` → `patch_summary_official` → `evaluate ∥ VLM` → 链接 VLM 结果 → `finalize`（生成 **11 维报告**）。

**tmux 后台：**

```bash
bash scripts/run_tmux_repro_no_gt.sh
# 查看: tail -f logs/repro_no_gt_*.log
```

### 2. 冒烟测试（ep1–2，约几分钟）

```bash
bash scripts/smoke_test_no_gt.sh
```

### 3. evaluate 已跑完，只补汇总

等 `results/generated_results.json` 出现后再执行：

```bash
bash scripts/finalize_eval_output.sh \
  --eval-root output/my_run \
  --model-name my_model
```

### 4. 手动分步（等价于一键脚本）

```bash
python lib/prepare_eval.py \
  --video-dir /path/to/mp4 \
  --dataset-root /cpfs01/lxy_workspace/nvme/worldmodel/WorldArena_Robotwin2.0/WorldArena_Track_1_dataset \
  --out-dir output/my_run \
  --episodes "1-1000" \
  --gt-stub-only

python lib/patch_summary_official.py \
  --eval-root output/my_run \
  --official-root /cpfs01/lxy_workspace/nvme/worldmodel/WorldArena_Robotwin2.0/WorldArena_Track_1_dataset \
  --video-dir /path/to/mp4

bash no_gt/run_evaluate.sh --eval-root output/my_run --gpu 0 --8-dims
bash no_gt/run_vlm.sh --eval-root output/my_run --gpu 7 --model-name my_model

bash scripts/finalize_eval_output.sh --eval-root output/my_run --model-name my_model
```

### 5. 15 维完整 EWM（含 with_gt 4 维，需真实 GT）

```bash
bash scripts/run_official_repro.sh
```

---

## 输入与输出

### 输入

| 项 | 要求 |
|----|------|
| 视频目录 `--video-dir` | `episode{N}.mp4`，N=1..1000 |
| 官方数据集 | `WorldArena_Track_1_dataset`（`first_frame/` + `instructions/`） |
| no_gt | `prepare_eval.py` 加 `--gt-stub-only` |
| with_gt | 需真实 GT mp4，不加 `--gt-stub-only` |

### 输出（`EVAL_ROOT`）

| 文件 | 说明 |
|------|------|
| **`plan_eval_report.json`** | **最终 11 维报告**：aggregate + leaderboard_display + per_episode |
| `results/generated_results.json` | evaluate 8 维原始结果（8 维全跑完才写入） |
| `results_vlm/<model>/*_official_intern.json` | VLM 3 维逐视频结果 |

归档目录：`output/wow_gen_YYYYMMDD_HHMMSS/`（由 `finalize_eval_output.sh` 复制报告与原始结果）。

**读 11 维分数：** `plan_eval_report.json` → `metrics.leaderboard_display`（0–100 显示分）或 `metrics.aggregate`（0–1）。

可选：若需与官方 Wow 榜对比，finalize 时加 `--compare-official`（见 [docs/USAGE.md](docs/USAGE.md)）。

---

## scripts/ 脚本索引

| 脚本 | 用途 | 推荐 |
|------|------|:----:|
| `run_official_repro_no_gt.sh` | 11 维 no_gt 一键流水线 | ✅ 主入口 |
| `run_tmux_repro_no_gt.sh` | tmux 后台跑上一脚本 | ✅ 长跑 |
| `finalize_eval_output.sh` | 汇总 11 维报告 + 归档 | ✅ |
| `setup_qwen3_vlm.sh` / `download_qwen3_vlm.sh` | VLM 环境与权重 | ✅ 首次 |
| `smoke_test_no_gt.sh` | ep1–2 冒烟 | ✅ 调试 |
| `run_official_repro.sh` | 15 维（11 + with_gt 4） | ⚠️ 需 GT |
| `align_official_wow_gen.sh` | 仅重跑 wow_gen 的 VLM（外部分片） | ⚠️ 场景专用 |
| `retry_official_vlm.sh` | VLM OOM 补跑 | ⚠️ |
| `run_wow_gen_no_gt.sh` / `finish_wow_gen_vlm.sh` | 早期 wow_gen 编排 | ❌ legacy |

`upstream/run_*.sh` 为官方原始入口，**本仓库流水线不调用**；实际走 `no_gt/run_*.sh` + `lib/`。

更多 VLM 对齐细节见 [`docs/OFFICIAL_ALIGN.md`](docs/OFFICIAL_ALIGN.md)。

---

## 六大类与 16 维指标

论文将 16 个数值指标归入 **6 个子维度**（Figure 2），汇总为 **EWMScore**（§3.4，Appendix A.17 归一化到 [0,1]）。

| 大类（英文） | 中文 | 指标数 |
|--------------|------|--------|
| Visual Quality | 视觉质量 | 3 |
| Motion Quality | 运动质量 | 3 |
| Content Consistency | 内容一致性 | 3 |
| Physics Adherence | 物理合理性 | 2 |
| 3D Accuracy | 三维精度 | 2 |
| Controllability | 可控性 | 3 |

### 全指标对照表

| 大类 | 官方指标名 | 代码字段名 | 需 GT | EWM | 本仓库 | 运行入口 |
|------|-----------|-----------|:-----:|:---:|--------|----------|
| **视觉质量** | Image Quality | `image_quality` | 否 | ✓ | `no_gt/` | `evaluate.py` |
| | Aesthetic Quality | `aesthetic_quality` | 否 | ✓ | `no_gt/` | `evaluate.py` |
| | JEPA Similarity | `jepa_similarity` | **是** | ✓ | `with_gt/` | `JEDi/batch.py` |
| **运动质量** | Dynamic Degree | `dynamic_degree` | 否 | ✓ | `no_gt/` | `evaluate.py` |
| | Flow Score | `flow_score` | 否 | ✓ | `no_gt/` | `evaluate.py` |
| | Motion Smoothness | `motion_smoothness` | 否 | ✓ | `no_gt/` | `evaluate.py`（VFIMamba） |
| **内容一致性** | Subject Consistency | `subject_consistency` | 否 | ✓ | `no_gt/` | `evaluate.py` |
| | Background Consistency | `background_consistency` | 否 | ✓ | `no_gt/` | `evaluate.py` |
| | Photometric Consistency | `photometric_smoothness` | 否 | ✓ | `no_gt/` | `evaluate.py` |
| **物理合理性** | Interaction Quality | `interaction_quality` | 否 | ✓ | `no_gt/` | `VLM_judge.py` |
| | Trajectory Accuracy | `trajectory_accuracy` | **是** | ✓ | `with_gt/` | `evaluate.py` + SAM3 |
| **三维精度** | Depth Accuracy | `depth_accuracy` | **是** | ✓ | `with_gt/` | `evaluate.py` |
| | Perspectivity | `perspectivity` | 否 | ✓ | `no_gt/` | `VLM_judge.py` |
| **可控性** | Instruction Following | `instruction_following` | 否 | ✓ | `no_gt/` | `VLM_judge.py` |
| | Semantic Alignment | `semantic_alignment` | **是** | ✓ | `with_gt/` | `evaluate.py` |
| | Action Following | `action_following` | **是** | ✓ | **未实现** | — |

**非 EWM 参考项**（`with_gt/`，可选 `--with-psnr-ssim`）：`psnr`、`ssim`。

---

## lib/ 模块

| 模块 | 作用 |
|------|------|
| `prepare_eval.py` | 扫 mp4 → `summary.json` → 调 `preprocess_datasets.py` 抽帧 → 生成 `worldarena_eval_config.yaml` |
| `patch_summary_official.py` | 对齐官方 instructions / first_frame，建 `gen_symlinks_official/` |
| `build_eval_config.py` | 填充各指标 ckpt 路径 |
| `aggregate_results.py` | 合并 8 维 + 3 维 → **`plan_eval_report.json`（11 维报告）** |
| `compare_official.py` | （可选）与 Wow 榜对比 |
| `official_metrics.py` | 指标名映射、榜单显示格式 |
| `merge_vlm_retry.py` / `merge_metric_result.py` | VLM / 单维补跑结果合并 |

---

## 目录结构

```
worldarena_metrics/
├── README.md
├── config/paths.yaml
├── docs/USAGE.md              # 使用文档（推荐阅读）
├── docs/OFFICIAL_ALIGN.md
├── lib/                       # Python 编排与汇总
├── no_gt/                     # 11 维：run_evaluate.sh, run_vlm.sh
├── with_gt/                   # 4 维 EWM + JEPA
├── scripts/                   # 一键流水线（见上表）
├── upstream/                  # → WorldArena_eval/video_quality（官方）
├── output/                    # 各次评测输出（含 plan_eval_report.json）
├── logs/                      # 流水线日志
└── cache/eval_stub/           # no_gt GT 占位
```

---

## 常见问题

**`generated_results.json` 中途看不到？**  
8 维 evaluate 全部跑完后才写入；finalize 需在此之后执行。

**VLM 与 evaluate 能否并行？**  
可以，一键脚本默认双 GPU 并行（`GPU_EVAL` + `GPU_VLM`）。

**`evaluate.py` 报 `EADDRINUSE port 29500`？**  
重启时设 `MASTER_PORT=29613 WORLD_SIZE=1`。

**视频分辨率？**  
官方提交包为 1000×640×480；混分辨率会导致 VLM 等指标偏离官方（如混分辨率 `wow_gen`）。

**no_gt 跳过 SAM3？**  
`config/paths.yaml` 中 `run.skip_sam3_no_gt: true`，由 `no_gt/run_evaluate.sh` 设置 `WORLDARENA_SKIP_SAM3=1`。

---

## 参考

- 论文：[arXiv:2602.08971](https://arxiv.org/abs/2602.08971)
- 官方仓库：[tsinghua-fib-lab/WorldArena](https://github.com/tsinghua-fib-lab/WorldArena)
- 榜单：[HF Space](https://huggingface.co/spaces/WorldArena/WorldArena)
- 数据集：[WorldArena_Robotwin2.0](https://huggingface.co/datasets/WorldArena/WorldArena_Robotwin2.0)
- 使用文档：[docs/USAGE.md](docs/USAGE.md)
- VLM 对齐：[docs/OFFICIAL_ALIGN.md](docs/OFFICIAL_ALIGN.md)
