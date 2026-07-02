"""Remaining sub-metrics (Visual / Content / Physics / 3D), thin wrappers over
the official WorldArena video_quality metrics. GT-dependent ones (Trajectory/
Depth/Interaction) only run on the local GT-val split.

STUB — fill in after Motion + IF/SA are working (D3). Do NOT re-implement
metrics; call the official implementations. Only the three motion metrics are
vendored under third_party/worldarena_metrics — vendor the files these need
(SAM3 / DINOv2 / Qwen-VL deps) when implementing this.
"""

from typing import Dict, Optional


def score_all(video_path: str, prompt: str, gt_path: Optional[str] = None) -> Dict[str, float]:
    """Return all 15 sub-metrics (see motionforge.eval.ewmscore.ALL_METRICS).

    GT-free metrics computed always; GT-dependent ones require ``gt_path``.
    """
    raise NotImplementedError
