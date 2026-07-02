"""Controllability via Qwen3-VL — Instruction Following / Semantic Alignment.

GT-free judge (v2 §7.2 P1). Guard these to 88+ without sacrificing Motion.

STUB — implement during the eval-skeleton stage (D2).
"""

from typing import Dict


def score_controllability(video_path: str, prompt: str) -> Dict[str, float]:
    """Return {"instruction_following", "semantic_alignment"} in [0, 100]."""
    raise NotImplementedError
