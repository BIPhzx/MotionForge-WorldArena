"""Video I/O helpers shared by inference and self-distillation."""

from typing import List

import numpy as np
from PIL import Image
import imageio


def frames_to_uint8(frames: List) -> np.ndarray:
    """Stack a list of PIL.Image / ndarray frames into a (T, H, W, 3) uint8 array."""
    arr = [
        np.array(f, dtype=np.uint8) if isinstance(f, Image.Image)
        else np.clip(f, 0, 255).astype(np.uint8)
        for f in frames
    ]
    return np.stack(arr, axis=0)


def save_video(frames: List, path: str, fps: int = 24) -> None:
    """Write frames (list of PIL.Image or ndarray) to an mp4 at ``path``."""
    out_np = frames_to_uint8(frames)
    imageio.mimwrite(path, list(out_np), fps=fps)
