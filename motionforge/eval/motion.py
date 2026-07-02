"""Motion metrics — Flow Score / Dynamic Degree / Motion Smoothness.

The P0 main battleground (v2 §7.2): GT-free, computable on the test set, and the
red line for training (a checkpoint dropping below the raw-Wan2.2 baseline on
Flow/Dynamic is stopped/rolled back).

We do NOT re-implement the metrics — we wrap the official WorldArena classes
(``FlowScore`` / ``DynamicDegree`` / ``MotionSmoothnessMetric``) via
``motionforge.eval._worldarena``. Scores are returned in their raw metric units
(flow magnitude; dynamic ∈ [0,1]; smoothness = ssim·log1p(diff)); the red-line
compares them *relatively* to the raw-Wan2.2 baseline, so no [0,100] norm is
needed here (that belongs to the full EWMScore aggregation).
"""

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from easydict import EasyDict as edict

from motionforge.eval._worldarena import (
    DEFAULT_RAFT_CKPT,
    DEFAULT_VFIMAMBA_CKPT,
    get_flow_score_cls,
    get_dynamic_degree_cls,
    get_motion_smoothness_cls,
)

MOTION_METRICS = ["flow_score", "dynamic_degree", "motion_smoothness"]
# RAFT metrics that gate training (v2 §6.2). Smoothness is reported, not gating.
REDLINE_METRICS = ["flow_score", "dynamic_degree"]


def _raft_args(ckpt_path: str) -> edict:
    """The arg bundle both FlowScore and DynamicDegree expect (full RAFT)."""
    return edict({
        "model": ckpt_path,
        "small": False,
        "mixed_precision": False,
        "alternate_corr": False,
    })


class MotionScorer:
    """Load the official Motion metrics once, score many videos.

    Flow + Dynamic share one RAFT checkpoint. Motion Smoothness (VFIMamba) is
    optional: if its weight or heavy deps (e.g. mamba_ssm) are missing, it is
    skipped with a warning so the flow/dynamic red line still runs.
    """

    def __init__(
        self,
        raft_ckpt: str = DEFAULT_RAFT_CKPT,
        vfimamba_ckpt: Optional[str] = DEFAULT_VFIMAMBA_CKPT,
        device: str = "cuda",
        with_smoothness: bool = True,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        args = _raft_args(raft_ckpt)
        self._flow = get_flow_score_cls()(args, self.device)
        self._dynamic = get_dynamic_degree_cls()(args, self.device)

        self._smooth = None
        if with_smoothness:
            try:
                cls = get_motion_smoothness_cls()
                self._smooth = cls(vfimamba_ckpt, device=self.device)
            except Exception as exc:  # missing weight / mamba_ssm / etc.
                warnings.warn(
                    f"motion_smoothness disabled ({type(exc).__name__}: {exc}). "
                    "Flow + Dynamic (the red line) still run."
                )

    def score_motion(self, video_path: str) -> Dict[str, float]:
        out = {
            "flow_score": float(self._flow.infer(video_path)),
            "dynamic_degree": float(self._dynamic.infer(video_path)),
        }
        if self._smooth is not None:
            out["motion_smoothness"] = self._score_smoothness(video_path)
        else:
            out["motion_smoothness"] = float("nan")
        return out

    def _score_smoothness(self, video_path: str) -> float:
        # MotionSmoothnessMetric scores from decoded frames (np.ndarray list).
        from WorldArena.utils import read_video_frames_cv2  # official reader
        frames = read_video_frames_cv2(video_path)
        if len(frames) < 3:
            return float("nan")
        return float(self._smooth._compute_scores(frames))

    def score_videos(
        self, video_paths: List[str]
    ) -> Tuple[List[Dict], Dict[str, float]]:
        """Return (per-video rows, aggregate mean per metric over finite values)."""
        rows = []
        for p in video_paths:
            scores = self.score_motion(p)
            rows.append({"video_path": p, **scores})
        aggregate = {}
        for m in MOTION_METRICS:
            vals = [r[m] for r in rows if r.get(m) is not None and np.isfinite(r[m])]
            aggregate[m] = float(np.mean(vals)) if vals else float("nan")
        return rows, aggregate


def score_motion(video_path: str) -> Dict[str, float]:
    """One-off convenience (builds a scorer each call — prefer MotionScorer)."""
    return MotionScorer().score_motion(video_path)
