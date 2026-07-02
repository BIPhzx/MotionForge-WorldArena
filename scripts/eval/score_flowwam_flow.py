"""Score a handful of outputs/flowwam_result videos with the SAME eval RAFT
flow_score, isolating resolution from real motion.

flowwam_result is a DIFFERENT generation at 1104x816; step-10000 is 640x480.
flow_score = absolute mean optical-flow magnitude (RAFT, adjacent frames, whole-
frame pixel mean, NO GT, NO resize) → magnitude scales with resolution. So we
score each flowwam video twice: native 1104x816 AND downscaled to 640x480, next
to the step-10000 640x480 number for the same episode.

Run:
    conda activate worldarena_metrics
    export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
    CUDA_VISIBLE_DEVICES=0 python scripts/eval/score_flowwam_flow.py
"""

import os
import sys
import types
import tempfile

import numpy as np
import cv2
import torch
from easydict import EasyDict as edict

REPO = "/data/nvme0n1/hzx_workspace/MotionForge-WorldArena"
UPSTREAM = os.path.join(REPO, "third_party/worldarena_eval/upstream")
PKG_ROOT = os.path.join(UPSTREAM, "WorldArena")
THIRD_PARTY = os.path.join(PKG_ROOT, "third_party")
RAFT_CKPT = os.path.join(REPO, "models/worldarena_eval/raft_model/models/raft-things.pth")
FLOWWAM = os.path.join(REPO, "outputs/flowwam_result")
STEP10K = os.path.join(REPO, "outputs/eval/test_step10000/step-10000_test")

FLOW_MIN, FLOW_MAX = 0.0531, 8.9414  # upstream WorldArena/__init__.py:41
SIZE = (640, 480)  # (W, H)

# spread of high / low motion episodes (step-10000 flow known from prior run)
EPISODES = ["episode10", "episode103", "episode1", "episode1000",
            "episode105", "episode100", "episode110", "episode111"]


def flow_display(raw_px: float) -> float:
    norm = max(0.0, min(1.0, (raw_px - FLOW_MIN) / (FLOW_MAX - FLOW_MIN)))
    return round(norm * 100.0, 2)


def load_flow_score_cls():
    for p in (UPSTREAM, THIRD_PARTY):
        if p not in sys.path:
            sys.path.insert(0, p)
    if "WorldArena" not in sys.modules:
        pkg = types.ModuleType("WorldArena")
        pkg.__path__ = [PKG_ROOT]
        pkg.__package__ = "WorldArena"
        sys.modules["WorldArena"] = pkg
    from WorldArena.flow_score import FlowScore
    return FlowScore


def downscale_copy(src_mp4, dst_mp4, size):
    cap = cv2.VideoCapture(src_mp4)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v") # type: ignore
    writer = cv2.VideoWriter(dst_mp4, fourcc, 24, size)
    while cap.isOpened():
        ret, f = cap.read()
        if not ret:
            break
        writer.write(cv2.resize(f, size, interpolation=cv2.INTER_AREA))
    cap.release()
    writer.release()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    FlowScore = load_flow_score_cls()
    args = edict({"model": RAFT_CKPT, "small": False,
                  "mixed_precision": False, "alternate_corr": False})
    scorer = FlowScore(args, device)
    tmp = tempfile.mkdtemp(prefix="flowwam_")
    print(f"[setup] device={device}")
    print(f"\n{'episode':12s} {'flowwam@1104x816':>17s} {'flowwam@640x480':>16s} {'step10k@640x480':>16s}")
    print("-" * 64)
    fw_native, fw_ds, s10k = [], [], []
    for ep in EPISODES:
        fw = os.path.join(FLOWWAM, ep + ".mp4")
        st = os.path.join(STEP10K, ep + ".mp4")
        raw_fw = scorer.infer(fw); d_fw = flow_display(raw_fw)
        ds = os.path.join(tmp, ep + "_640.mp4"); downscale_copy(fw, ds, SIZE)
        raw_ds = scorer.infer(ds); d_ds = flow_display(raw_ds)
        d_st = flow_display(scorer.infer(st)) if os.path.exists(st) else float("nan")
        fw_native.append(d_fw); fw_ds.append(d_ds); s10k.append(d_st)
        print(f"{ep:12s} {d_fw:17.2f} {d_ds:16.2f} {d_st:16.2f}")
    print("-" * 64)
    print(f"{'MEAN':12s} {np.mean(fw_native):17.2f} {np.mean(fw_ds):16.2f} {np.nanmean(s10k):16.2f}")
    print(f"\nflowwam native 1104x816 vs its own 640x480 downscale isolates pure")
    print(f"resolution inflation; @640x480 columns are the apples-to-apples motion.")


if __name__ == "__main__":
    main()
