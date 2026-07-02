# CLAUDE.md — WorldArena Track-1 刷榜项目

> 持久上下文，每次会话开头都会读。**真实现状以本文件 + `README.md` + `memory/` 为准。**

## STATUS（2026-07-02）
**「Wan2.2-TI2V-5B + 轻量 LoRA」这条线已归档。** 别再调 5B 上的 LoRA。LoRA 最优 = `ckpt/stage1_r128_full/step-10000.safetensors` @ cfg5 → **11 维 GT-free 代理 57.24**（1000-ep 测试集）。视频 `outputs/eval/test_step10000/step-10000_test/`，报告 `outputs/eval/wa11_test/step-10000/`。

### 归档后实验（2026-07-02，均已实测）
- ✅ **SeedVR2 Stage-2 超分**（解耦 refiner，在 LoRA 冠军输出上做）：**57.24 → 59.40（+2.16，全 1000-ep 测试集）= 当前最优代理**。主推力 image_quality 36→51、perspectivity 86→93；photometric/smoothness 小回退；flow/dynamic 涨是分辨率虚高（非真增益）。报告 `outputs/eval/wa11_test_sr_full1000/step-10000_sr/`。见 [[seedvr2-stage2-superres]]。
- ❌ **5B 全参微调 step-42000**（`ckpt/stage1_full_ft/step-42000.safetensors`，clean50+randomized500 混合 24300 行，lr1e-5）：**55.75 < 57.24，输给 LoRA**。逐维：photometric +8.9/perspectivity +1.0 涨，但 flow −7.2/IF −4.9/dynamic −4.7/smoothness −3.7/background −3.3/subject −2.7 掉；val250 GT 维也全输（trajectory 37→18、depth 91→83、IF 71→59）。判因 = **randomized500 11:1 占比的视觉域偏移**拖垮 fixed-scene 测试。且 step-42000 是 **OOM 中断的中间 ckpt**（非收敛终点）。报告 `outputs/eval/wa11_test/step-42000/`。
- ⚖️ **全参「能不能不破坏物理 + 追平/超越 LoRA」专项验证（2026-07-02，全部实测，val250 同口径）**：
  - **物理破坏是 init 问题、不是全参本身**：从底模起步全参全崩（combined 13.1 / clean50 lr1e-5 14.9 / partial-freeze 13.5 / step-42000 18.5）；但把 LoRA 先融进底模当起点（`scripts/infer/merge_lora_to_dit.py` → `ckpt/merged_lora10k`），全参物理**全程 ≥ LoRA**：merge step-0 traj 38.4 → lr5e-6 训到 step-6000 traj 39.9/depth 93.0（> LoRA 37.2/91.0），连 **lr2e-5（4×）训 2500 步也守住**（traj 38.9/depth 92.5）。好起点极鲁棒。
  - **但追平 ≠ 超越；headroom 是数据/容量瓶颈，非方法/LR 瓶颈**：IF/interaction 在任何 LR 下相对 LoRA 只动 +0.04~0.07（VLM 1-5 尺度，噪声级）——lr5e-6 IF 3.61/inter 3.36、lr2e-5 IF 3.64/inter 3.37 vs LoRA 3.57/3.32。全参只是**用 10GB 全参代价复刻 LoRA**。→ **NO-GO：5B 全参线作为「超越 LoRA 的手段」关闭**。
  - 产物：`scripts/eval/{_run_b3.sh,_run_b3_extend.sh,_run_b3_hilr.sh,_shard_vlm.sh}`（后者 = 8 卡分片 VLM，上游 VLM_judge 单卡提速 ~N×）；报告 `outputs/eval/wa15_val250_ftmergelr5e6{4000,6000}_15d/`、`.../wa15_val250_ftmergelr2e52500/`。见 [[b3-fullft-preserves-physics]]。
- 结论：**5B 容量触顶**已被全参专项验证进一步坐实（连全参都推不动 IF/interaction）；超分是当前唯一确认的净增益方向。**在 5B 上继续折腾全参 / LR / 数据配比已无意义**——真正撬 headroom 的杠杆是**扩容（A14B）或扩数据多样性**，见 [[a14b-and-control-options]]。
- 完整归档与教训见 memory：[[experiment-archived-5b-lora]]、[[b3-fullft-preserves-physics]]、[[experiment-findings-2026-06-26]]、[[stripped-prompt-ab-dead]]、[[approach-findings-2026-06-24]]。

## WHY
冲 WorldArena Track-1（EWMScore_P）榜 top-10，8×H200 单节点。前 12 名挤在 70.7–72.3，#1 PAIWorld 72.31。
⚠️ 本地主代理只算 **11/15** 维 GT-free（缺 JEPA / Semantic / Trajectory / Depth，需 GT；val250 上可用 `_run_B_val250_baseline_15d.sh` 补齐 15 维），**代理分（57.24 / 超分 59.40）不能直接对标 15 维榜分**。

### EWMScore_P 公式（榜单逆向验证）
**= 15 个归一化子指标的算术平均 / 15**（非六维平均）。维度权重 = 子指标数 / 15：
- Motion (3)：Dynamic Degree、Flow Score、Motion Smoothness
- Visual (3)：Aesthetic、Image、JEPA Similarity
- Content (3)：Background、Photometric、Subject
- Controllability (2)：Instruction Following、Semantic Alignment
- Physics (2)：Interaction Quality、Trajectory Accuracy
- 3D (2)：Depth、Perspectivity

## 实验证伪的旧假设（别再踩）
1. ❌ **「运动塌陷是头号风险」错了**：本数据上 LoRA 让 flow/dynamic/smoothness 全部**上升**，从不塌。测试集 flow≈20 / dynamic≈31 偏低是**测试集本身偏静（固有）**，非 prompt、非 ckpt 可改（都验过）。
2. ❌ **「死盯 Flow/Dynamic 红线选 ckpt」误导**：flow/dynamic 高 ≠ 好（曾选出最差的混乱运动 ckpt）。要看 coherence(smoothness)+IF。
3. ❌ **24-ep val 选型 = 噪声**：≤~2 分差异不可信（step-15000 在 24-ep val 赢 +2.2，全测试集反而输）。**只认全 1000-ep 测试集（或 ≥150–250 GT-val）的差异。**
4. ❌ 去前缀（strip 反运动 boilerplate）：56.69<57.24，运动没涨、IF 掉。
5. ❌ 全参/非A14B 的禁令解除：full-FT 已 wire（YAML `trainable_models: dit` + `env/accelerate/zero3.yaml`），是后续可选项。

### 真实可动余量（按实测，非设想）
- 🔥 **Instruction Following（76.7）+ Interaction Quality（67.1）** —— 唯一真有头部空间的维，**受 5B 容量限制**（双臂/长程任务），靠扩容/扩数据。
- 🟢 已强、要**守住别掉**：background 88.2 / perspectivity 86.2 / subject 80.7 / smoothness 74.0。
- ⬜ **放弃**：image 36 / aesthetic 38 / photometric 31（仿真渲染封顶或归一地板）；flow/dynamic（测试集固有）。

## HOW — 工程纪律（始终有效）
### 复用开源，不裸写
- 代码真正引用的上游已 vendored 进 `./third_party/`（见 `third_party/README.md`），`./refs/` 仅上游全量参考（gitignore）：
  - `third_party/diffsynth/` —— vendored Wan 专用 DiffSynth（**任何 Wan/DiffSynth 调用先来这核实真实签名，绝不凭记忆写**；已支持 A14B 双专家 dit+dit2）
  - `third_party/worldarena_eval/` —— **完整 11 维 GT-free EWMScore 代理**（8×evaluate + 3×Qwen3-VL），就是主评测，别自己复刻
  - `third_party/flowwam/generate_summary.py` —— 提交打包格式
- **单一 Wan 触点**：所有扩散调用走 `motionforge/models/pipeline.py:build_pipeline`，其余代码 backend-agnostic。

### 数据集事实（已核实）
- 训练源 = RoboTwin 2.0 `aloha-agilex_clean_50`（50 任务 × 50 = 2500；用 **2250 训 / 250 GT-val**，按任务 45/5 切，丢约 225 静态片段）。
- **未用**：`aloha-agilex_randomized_500`（50×500 = **25000** 域随机化视频，zip 内含 mp4+hdf5）—— 后续扩数据杠杆，但相对 fixed-scene 测试是**视觉域偏移**。
- WA Track-1 测试集 = **独立 1000-ep** benchmark（`data/worldarena_track1/`，`fixed_scene_task`，首帧+单指令，GT 在服务器侧；与训练 0/1000 像素重叠）。
- 121 帧、单指令、640×480、`input_image`=首帧、`tiled=True`。

## 评测（最重要的纪律）
- 主评测 = `scripts/eval/score_testset_11dim.sh`（1000-ep 分片合并）/ `score_ckpt_11dim.sh`（小样本）。env=`worldarena_metrics`（+`LD_LIBRARY_PATH=$CONDA_PREFIX/lib`）。
- **15 维带 GT 评测** = `scripts/eval/_run_B_val250_baseline_15d.sh`（val250 + GT `data/robotwin_clean50/val_worldarena_gt`，补齐 JEPA/semantic/trajectory/depth 这 4 个需 GT 的维）。复刻 vendored `run_official_repro.sh` 6 步。SAM3 tracking 是单卡瓶颈 → `scripts/eval/_shard_tracking_val42k.sh` 按 episode 分片多卡预跑（可断点续，主流程秒跳）。
- `motionforge/eval/run_motion.py` = 本地快速 motion 红线（flow/dynamic/smoothness），只作粗筛，**别当质量信号**。
- **选型只信全测试集**（见证伪#3）。

### 评测流水线踩过的坑（写脚本前必看）
1. ⚠️ **dist 端口**：`evaluate.py` 走 torch 分布式 init，默认端口 29500，**多个 eval 并发会 EADDRINUSE 静默崩**（曾因此丢 8 个 no_gt 维）。每路 evaluate.py 必须显式 `MASTER_ADDR=127.0.0.1 MASTER_PORT=<唯一>`。
2. ⚠️ **`evaluate.py` 不跨调用合并**：`--overwrite` = 删整个 `generated_results.json` 从空重写；不带且文件已存在 = 整段跳过。所以 no_gt(8 维) 与 with_gt(3 维) 两次独立调用**必然互相覆盖**。正解 = 各自另存 `_no_gt_8dims.json` / `_with_gt_3dims.json` 再 merge 回 `generated_results.json`（`aggregate_results.py` 只读这一个文件）。
3. ⚠️ **jepa（videojedi）联网取 JEDi config**：SSL/网络抖动会挂（非代码 bug）→ 加重试。

## 红线 / 禁止事项
- ❌ 不用闭源模型（Kling/Runway/Sora）输出当训练数据（外部数据规则 + ToS + off-manifold）。
- ❌ 不拿官方指标提取器当训练 loss（reward-hack）。
- ❌ 不凭记忆写 Wan/DiffSynth API —— 一律核 `third_party/diffsynth/`。
- ❌ 不在 24-ep val 上做选型决策（用全测试集）。

## 会话节奏
Explore→Plan→Implement，**先 Plan Mode 出方案、确认后再动手**，小步切任务。后台长任务（生成/评测/训练）用 background 跑，完成会自动回调。
当前阶段：5B+LoRA 已归档；**超分（Stage-2）已确认净增益 59.40 = 当前冠军**；**全参线已彻底验证并关闭**——物理可从 LoRA-merged 好起点守住（≥ LoRA），但任何 LR 都推不动 IF/interaction（数据/容量瓶颈），全参只是昂贵复刻 LoRA。**下一步方向由用户拍板**：真正撬 headroom 的是 A14B 扩容 / 扩数据多样性（VACE / FlowWAM 仍可选），见 [[a14b-and-control-options]]。

## 关键路径文件
- `README.md` —— 工程现状、真实 workflow、结果（**已与现状同步，优先看**）
- memory 笔记（自动加载索引 `MEMORY.md`）—— 归档结论 + 教训 + 后续选项（A14B/全参/VACE/FlowWAM 分叉见 [[a14b-and-control-options]]）
- `third_party/` —— vendored 上游（diffsynth + worldarena_eval + flowwam）
