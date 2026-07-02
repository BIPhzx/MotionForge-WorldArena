"""Static-episode filtering (v2 §5.1 A, §6.2).

RoboTwin has slow/static episodes; training on them collapses Dynamic Degree /
Flow Score. Filter or cap their proportion at the source — "don't teach the model
to not move". Reuses the same Motion signal as offline eval: mean optical-flow
magnitude over the clip (GT-free, computed from the generated/source video only).
"""

from typing import List

import cv2
import numpy as np


def flow_score(video_path: str, stride: int = 4, max_side: int = 160) -> float:
    """Mean Farneback optical-flow magnitude over a video (GT-free Motion proxy).

    Frames are sampled every *stride* frames and downscaled so the longer side is
    ``max_side`` for speed; the score is the mean per-pixel flow magnitude across
    the sampled consecutive pairs. Higher = more motion. Returns 0.0 for clips
    with fewer than two readable frames.
    """
    cap = cv2.VideoCapture(video_path)
    prev = None
    mags = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                h, w = frame.shape[:2]
                scale = max_side / max(h, w)
                if scale < 1.0:
                    frame = cv2.resize(frame, (round(w * scale), round(h * scale)),
                                       interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if prev is not None:
                    flow = cv2.calcOpticalFlowFarneback(
                        prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                    mags.append(float(np.linalg.norm(flow, axis=2).mean()))
                prev = gray
            idx += 1
    finally:
        cap.release()
    return float(np.mean(mags)) if mags else 0.0


def is_static(video_path: str, flow_threshold: float) -> bool:
    """True if the episode's motion is below threshold (a candidate to drop)."""
    return flow_score(video_path) < flow_threshold


def filter_static(video_paths: List[str], flow_threshold: float) -> List[str]:
    """Return only the sufficiently-dynamic episodes."""
    return [p for p in video_paths if not is_static(p, flow_threshold)]
