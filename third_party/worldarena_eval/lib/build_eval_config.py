"""生成 evaluate.py 使用的 worldarena_eval_config.yaml（无 action_following ckpt）。"""
from __future__ import annotations

from pathlib import Path

import yaml

from paths_util import load_paths, models_root, third_party_root


def build_eval_config(
    out_path: Path,
    *,
    generated_dataset: Path,
    gt_dataset: Path,
    results_dir: Path,
    model_name: str | None = None,
) -> Path:
    paths = load_paths()
    mr = str(models_root())
    tp = str(third_party_root())
    name = model_name or generated_dataset.name.replace("_dataset", "")

    cfg = {
        "model_name": name,
        "data": {
            "gt_path": str(gt_dataset.resolve()),
            "val_base": str(generated_dataset.resolve()),
        },
        "save_path": str(results_dir.resolve()),
        "ckpt": {
            "semantic_alignment": {
                "caption": paths.get("vlm_model") or f"{mr}/Qwen2.5-VL-7B-Instruct",
                "CLIP": f"{mr}/clip-vit-base-patch16",
            },
            "depth_accuracy": f"{mr}/depth-anything",
            "aesthetic_quality": {
                "clip": f"{mr}/clip_model/ViT-L-14.pt",
                "aesthetic_head": f"{mr}/aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth",
            },
            "background_consistency": {
                "clip": f"{mr}/clip_model/ViT-B-32.pt",
                "raft": f"{mr}/raft_model/models/raft-things.pth",
            },
            "dynamic_degree": {
                "raft": f"{mr}/raft_model/models/raft-things.pth",
            },
            "flow_score": {
                "raft": f"{mr}/raft_model/models/raft-things.pth",
            },
            "photometric_smoothness": {
                "cfg": f"{tp}/SEA-RAFT/config/eval/spring-M.json",
                "model": f"{tp}/checkpoints/Tartan-C-T-TSKH-spring540x960-M.pth",
            },
            "motion_smoothness": {
                "model": f"{tp}/checkpoints/VFIMamba.pkl",
            },
            "image_quality": {
                "musiq": f"{mr}/pyiqa_model/musiq_spaq_ckpt-358bb6af.pth",
            },
            "subject_consistency": {
                "repo": f"{mr}/dino_model/facebookresearch_dino_main",
                "weight": f"{mr}/dino_model/dino_vitbase16_pretrain.pth",
                "model": "dino_vitb16",
                "raft": f"{mr}/raft_model/models/raft-things.pth",
            },
            "sam3_model_ckpt": f"{mr}/sam",
            "vlm_model": paths.get("vlm_model"),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
    return out_path
