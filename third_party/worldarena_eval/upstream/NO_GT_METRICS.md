# WorldArena 无 GT（no-GT）视频指标说明

本文档对应当前 **`scripts/run_worldarena_no_gt.sh`** 里默认跑的 **8 个不依赖真值标注（no-GT）** 的维度，由 **`evaluate.py --dimension ...`** 依次评测生成视频（`config.yaml` 中 `data.val_base` 指向的数据）。

> 参考实现目录：`WorldArena/video_quality/WorldArena/*.py`；更完整的 benchmark 背景见仓库根目录 `WorldArena/README.md` 与论文 [WorldArena](https://arxiv.org/abs/2602.08971)。

---

## 一、会跑哪些指标（固定列表）

与 `run_worldarena_no_gt.sh` 中 `METRICS` 一致：

1. `aesthetic_quality`
2. `image_quality`
3. `subject_consistency`
4. `background_consistency`
5. `dynamic_degree`
6. `flow_score`
7. `photometric_smoothness`
8. `motion_smoothness`

这些指标 **不要求 GT 视频或 GT 光流**；仅对 **模型生成的帧序列 / 视频** 做统计。仍需在 `config.yaml` 的 `ckpt` 中配置各子模型权重路径（CLIP、RAFT、DINO、MUSIQ、SEA-RAFT、VFIMamba 等）。

---

## 二、各指标含义（与代码行为对齐）

| 指标 ID | 通俗含义 | 实现要点（代码侧） | 分数方向（一般理解） |
|--------|----------|-------------------|----------------------|
| **aesthetic_quality** | **美学质量**：画面在「审美预测」上的得分，偏主观美感/观感。 | 用 **CLIP ViT-L/14** 提帧特征，再经 **LAION aesthetic linear head**（`sa_0_4_vit_l_14_linear.pth`）回归得分；帧级分数平均到视频，再对视频平均。特征 L2 归一化后过线性层，实现里再 `/10` 做缩放。 | **越高越好**（同一套模型下相对可比）。 |
| **image_quality** | **技术图像质量**：清晰度、噪声、压缩伪影等「技术画质」。 | 使用 **PyIQA MUSIQ** 对每帧打分，再按帧平均；实现里整体会除以 100 做尺度归一。 | **越高越好**。 |
| **subject_consistency** | **主体一致性**：视频中主要物体/区域的外观是否随时间稳定、不漂移。 | 用 **DINO ViT-B/16** 提帧特征，相邻帧与首帧的 **余弦相似度** 组合平均；若 **RAFT 估计的动态程度** 很低（实现中与阈值 **0.1213** 比较），会对分数 **乘动态系数** 抑制「几乎静止却假高相似」的情况。 | **越高越好**（主体越稳定）。 |
| **background_consistency** | **背景一致性**：背景区域在时间上是否稳定、不乱跳。 | 用 **CLIP ViT-B/32** 帧特征，相邻帧与首帧的余弦相似度组合；同样用 **RAFT 动态程度** 在低于阈值时对分数 **加权衰减**。 | **越高越好**（背景越稳定）。 |
| **dynamic_degree** | **动态程度**：视频里运动有多「明显」（光流强度经软映射）。 | **RAFT** 估计相邻帧光流，取幅值分布高分位统计量，再与分辨率相关的阈值做 **sigmoid 软映射**，多帧平均得到连续动态分数。 | **越高表示运动越强**（不是「质量」好坏，而是运动量描述）。 |
| **flow_score** | **光流幅度分**：相邻帧平均光流幅值的整体水平。 | **RAFT** 逐对帧估计光流，取 **光流向量 L2 范数** 的空间平均，再对帧对平均。 | **越高表示平均运动幅度越大**（与 dynamic_degree 相关但定义更简单直接）。 |
| **photometric_smoothness** | **光度/时序平滑**：相邻帧在几何对齐意义下是否一致（光流前向–反向一致性）。 | **SEA-RAFT** 估计 `t→t+1` 与 `t+1→t` 光流，计算 **平均端点误差 EPE**；实现里用 **EPE 的倒数** 作为主项（EPE 越小则分数越大）；若动态程度很低同样会 **乘衰减因子**。代码注释中 EPE 本身 **越小越平滑**；汇总分数经 `1/mean(EPE)` 后 **越大表示越平滑一致**。 | **汇总分数越高越好**（越平滑、光流越一致）。 |
| **motion_smoothness** | **运动平滑度**：帧间运动是否连贯，中间帧是否像自然插值。 | **VFIMamba** 在偶数帧之间做视频插值预测中间帧，与真实奇数帧比较 **SSIM**，并乘以 `log(1 + 像素差)` 项；多段平均。 | **越高越好**（插值越接近真实中间帧、运动越连贯）。 |

---

## 三、实现上的耦合说明（读分时注意）

- **subject_consistency**、**background_consistency**、**photometric_smoothness** 在代码里与 **dynamic_degree（RAFT）** 有 **低运动惩罚**：当估计的动态分数 **≤ 0.1213** 时，会对主指标 **乘以该动态分数**，减轻「几乎不动」时的虚高。
- **dynamic_degree** 与 **flow_score** 都基于光流，但 **dynamic_degree** 做了 **软阈值归一**，**flow_score** 更接近 **原始平均流幅**。
- 运行前 **`processing/video_resize.py`** 通常会把 `val_base` 下帧图统一为 **640×480**，与各模型输入约定一致。

---

## 四、相关文件

| 用途 | 路径 |
|------|------|
| 指标列表（shell） | `project/worldmodel/scripts/run_worldarena_no_gt.sh`（变量 `METRICS`） |
| 入口 | `WorldArena/video_quality/evaluate.py` |
| 评测数据与权重路径 | `WorldArena/video_quality/config/config.yaml` |
| 运行参数（GPU、torchrun 进程数、是否跳过 resize） | `WorldArena/video_quality/config/run_no_gt.yaml` |
| 读入 YAML 的辅助脚本 | `project/worldmodel/scripts/apply_run_no_gt_config.sh`（由 `run_worldarena_no_gt*.sh` 自动 source） |
| 一键安装（可选） | `project/worldmodel/scripts/install_worldmodel_no_gt_one_by_one.sh` |
| 各指标实现 | `WorldArena/video_quality/WorldArena/{aesthetic_quality,imaging_quality,subject_consistency,background_consistency,dynamic_degree,flow_score,flow_aepe_metrics,motion_smoothness_metrics}.py` |
