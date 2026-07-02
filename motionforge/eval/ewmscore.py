"""EWMScore_P aggregation (v2 §7.1, leaderboard-reverse-engineered).

EWMScore_P = arithmetic mean of the 15 normalized sub-metrics / 15
(NOT a six-dimension average). Dimension weight = #sub-metrics / 15.
"""

from typing import Dict

# 15 sub-metrics grouped into 6 dimensions. Bold/new metrics per v2 noted inline.
GROUPS = {
    "Visual":          ["aesthetic", "image_quality", "jepa_similarity"],
    "Motion":          ["dynamic_degree", "flow_score", "motion_smoothness"],
    "Content":         ["background_consistency", "photometric_consistency", "subject_consistency"],
    "Physics":         ["interaction_quality", "trajectory_accuracy"],
    "3D":              ["depth_accuracy", "perspectivity"],
    "Controllability": ["instruction_following", "semantic_alignment"],
}

ALL_METRICS = [m for ms in GROUPS.values() for m in ms]  # 15 total


def ewmscore_p(sub: Dict[str, float]) -> float:
    """sub: 15 sub-metrics already normalized to [0, 100]. Returns the mean."""
    return sum(sub.values()) / 15.0


def dim_scores(sub: Dict[str, float]) -> Dict[str, float]:
    """Per-dimension score = mean of its sub-metrics."""
    return {d: sum(sub[k] for k in ks) / len(ks) for d, ks in GROUPS.items()}
