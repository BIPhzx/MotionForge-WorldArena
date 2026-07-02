# 无 GT 指标

不依赖 GT 视频，仅对生成帧序列评测。

## 指标

| 脚本 | 指标 |
|------|------|
| `run_evaluate.sh` | aesthetic_quality, image_quality, subject_consistency, background_consistency, dynamic_degree, flow_score, photometric_smoothness |
| `run_evaluate.sh --8-dims` | 上述 + motion_smoothness |
| `run_vlm.sh` | interaction_quality, perspectivity, instruction_following |

定义见 [`metrics.yaml`](metrics.yaml)；实现来自官方 `upstream/evaluate.py` 与 `VLM_judge.py`。

## 用法

```bash
# 准备数据（无 GT 用 --gt-stub-only）
python ../lib/prepare_eval.py \
  --video-dir /path/to/mp4 \
  --dataset-root /path/to/dataset \
  --out-dir ../output/my_run \
  --gt-stub-only

bash run_evaluate.sh --eval-root ../output/my_run --gpu 0
bash run_vlm.sh --eval-root ../output/my_run --gpu 0
```

环境：`config/paths.yaml` 中 `conda.no_gt` / `conda.vlm`。
