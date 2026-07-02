# 需 GT 指标（不含 action_following）

依赖 GT 视频帧、深度、轨迹或 GT mp4。

## 指标

| 脚本 | 指标 |
|------|------|
| `run_tracking.sh` + `run_evaluate.sh` | trajectory_accuracy, depth_accuracy, semantic_alignment |
| `run_evaluate.sh --with-psnr-ssim` | 上述 + psnr, ssim |
| `run_jepa.sh` | jepa_similarity |

定义见 [`metrics.yaml`](metrics.yaml)。

## 用法

```bash
# 准备数据（需真实 GT mp4，勿加 --gt-stub-only）
python ../lib/prepare_eval.py \
  --video-dir /path/to/gen_mp4 \
  --dataset-root /path/to/dataset \
  --out-dir ../output/my_run_gt

# trajectory 需先 SAM3 tracking
bash run_tracking.sh --eval-root ../output/my_run_gt --gpu 0
bash run_evaluate.sh --eval-root ../output/my_run_gt --gpu 0

# JEPA：GT 与生成 mp4 按 episode{N}.mp4 对齐
bash run_jepa.sh --eval-root ../output/my_run_gt \
  --real-dir /path/to/gt_mp4 \
  --gen-dir /path/to/gen_mp4 --gpu 0
```

**注意**：`trajectory_accuracy` 依赖 `gt_dataset/.../traj/traj.npy`，由 `detection_tracking --detect_gt` 在 GT 视频上生成。
