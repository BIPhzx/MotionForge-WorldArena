"""WorldArena 官方指标名与榜单显示（不含 action_following）。"""
from __future__ import annotations

import math
from typing import Any

SCHEMA = "worldarena_official_v1"
SPEC_REF = "WorldArena arXiv:2602.08971 Appendix A; normalized [0,1] via A.17"

CODE_TO_OFFICIAL: dict[str, str] = {
    "photometric_smoothness": "photometric_consistency",
}

LEGACY_TO_OFFICIAL: dict[str, str] = {
    "background_stability": "background_consistency",
    **CODE_TO_OFFICIAL,
}

VLM_CODE_TO_OFFICIAL: dict[str, str] = {
    "Interaction_Quality": "interaction_quality",
    "Perspectivity": "perspectivity",
    "Instruction_Following": "instruction_following",
}

NO_GT_EVAL: tuple[str, ...] = (
    "aesthetic_quality",
    "image_quality",
    "subject_consistency",
    "background_consistency",
    "dynamic_degree",
    "flow_score",
    "photometric_consistency",
    "motion_smoothness",
)

NO_GT_VLM: tuple[str, ...] = (
    "interaction_quality",
    "perspectivity",
    "instruction_following",
)

WITH_GT_EVAL: tuple[str, ...] = (
    "trajectory_accuracy",
    "depth_accuracy",
    "semantic_alignment",
    "psnr",
    "ssim",
)

WITH_GT_JEPA: tuple[str, ...] = ("jepa_similarity",)

ALL_OFFICIAL: frozenset[str] = frozenset(
    NO_GT_EVAL + NO_GT_VLM + WITH_GT_EVAL + WITH_GT_JEPA
)

METRIC_COMMENTS: dict[str, str] = {
    "aesthetic_quality": "美学质量 CLIP，[0,1]，↑越好",
    "image_quality": "技术画质 MUSIQ，[0,1]，↑越好",
    "subject_consistency": "主体一致性 DINO，[0,1]，↑越好",
    "background_consistency": "背景一致性 CLIP，[0,1]，↑越好",
    "dynamic_degree": "动态程度 RAFT top5%，[0,1]",
    "flow_score": "光流幅度 RAFT，[0,1]",
    "photometric_consistency": "光度一致性 SEA-RAFT，[0,1]，↑越好",
    "motion_smoothness": "运动平滑 VFIMamba，[0,1]，↑越好",
    "interaction_quality": "VLM 交互质量 1–5 → [0,1]，↑越好",
    "perspectivity": "VLM 视角合理性 1–5 → [0,1]，↑越好",
    "instruction_following": "VLM 指令遵循 1–5 → [0,1]，↑越好",
    "trajectory_accuracy": "轨迹 NDTW vs GT，[0,1]，↑越好",
    "depth_accuracy": "深度 AbsRel vs GT，[0,1]，↑越好",
    "semantic_alignment": "生成/GT caption CLIP 相似，[0,1]，↑越好",
    "jepa_similarity": "V-JEPA 特征相似，[0,1]，↑越好",
    "psnr": "像素 PSNR vs GT",
    "ssim": "结构 SSIM vs GT",
}


def to_official_name(key: str) -> str:
    return LEGACY_TO_OFFICIAL.get(key, CODE_TO_OFFICIAL.get(key, key))


def leaderboard_display(value: float) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return float("nan")
    v = float(value)
    if v < 0:
        return 0.0
    if 0.0 <= v <= 1.0:
        return round(v * 100.0, 2)
    if v > 100.0:
        return round(v, 2)
    return round(v, 2)


def mean_over_episodes(per_episode: dict[str, dict[str, float]]) -> dict[str, float]:
    if not per_episode:
        return {}
    keys = next(iter(per_episode.values())).keys()
    agg: dict[str, float] = {}
    for key in keys:
        vals = [per_episode[ep][key] for ep in per_episode if key in per_episode[ep]]
        if vals:
            agg[key] = sum(vals) / len(vals)
    return agg


def leaderboard_block(aggregate: dict[str, float]) -> dict[str, float]:
    return {k: leaderboard_display(v) for k, v in aggregate.items()}


def filter_official_row(row: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, val in row.items():
        if key.endswith("_reason") or not isinstance(val, (int, float)):
            continue
        name = to_official_name(key)
        if name in ALL_OFFICIAL:
            out[name] = float(val)
    return out
