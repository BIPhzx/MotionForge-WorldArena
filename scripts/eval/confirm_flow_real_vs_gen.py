"""One-off confirmation: does the official RAFT flow_score on REAL RoboTwin
episodes (resampled to 121f @640x480, exactly like the training target) match
the generated step-10000 videos (~19.63 display)?

If real-resampled ~= generated, then Flow~=20 is a data/metric ceiling (static
background dominates the whole-frame mean), NOT a sampling/fps/resolution bug or
a model motion deficit. See plan: wobbly-jumping-pebble.md.

Self-contained / cv2-only so it runs in the `worldarena_metrics` eval env
(decord / diffsynth are NOT assumed present). Reuses the SAME vendored RAFT
extractor that produced the leaderboard numbers:
    third_party/worldarena_eval/upstream/WorldArena/flow_score.py

Run:
    conda activate worldarena_metrics
    export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
    CUDA_VISIBLE_DEVICES=0 python scripts/eval/confirm_flow_real_vs_gen.py
"""

import os
import sys
import csv
import glob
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
RAFT_CKPT = os.path.join(
    REPO, "models/worldarena_eval/raft_model/models/raft-things.pth"
)
VAL_GT_CSV = os.path.join(REPO, "data/robotwin_clean50/meta/metadata_val_gt.csv")
GEN_GLOB = os.path.join(REPO, "outputs/eval/test_step10000/step-10000_test/episode*.mp4")
DATA_DIR = os.path.join(REPO, "data")

NUM_REAL = 20
NUM_GEN = 20
NUM_FRAMES = 121
SIZE = (640, 480)  # (W, H)

# flow_score normalization, identical to upstream WorldArena/__init__.py:41,46
FLOW_MIN, FLOW_MAX = 0.0531, 8.9414


def flow_display(raw_px: float) -> float:
    norm = (raw_px - FLOW_MIN) / (FLOW_MAX - FLOW_MIN)
    norm = max(0.0, min(1.0, norm))
    return round(norm * 100.0, 2)


def _uniform_resample_indices(total: int, n: int):
    """Mirror motionforge/data/dataset.py:108 (training/inference resample)."""
    if total <= 1:
        return [0] * n
    return [round(i * (total - 1) / (n - 1)) for i in range(n)]


def load_flow_score_cls():
    """Import upstream FlowScore while BYPASSING WorldArena/__init__.py (which
    eagerly pulls qwen/depth/scipy). Same pattern as motionforge/eval/_worldarena.py."""
    for p in (UPSTREAM, THIRD_PARTY):
        if p not in sys.path:
            sys.path.insert(0, p)
    if "WorldArena" not in sys.modules:
        pkg = types.ModuleType("WorldArena")
        pkg.__path__ = [PKG_ROOT]
        pkg.__package__ = "WorldArena"
        sys.modules["WorldArena"] = pkg
    from WorldArena.flow_score import FlowScore  # noqa: WPS433
    return FlowScore


def read_resample_write(src_mp4: str, dst_mp4: str):
    """Read all frames (cv2, BGR), uniform-resample to NUM_FRAMES, resize to SIZE,
    write mp4 @24fps. Returns native frame count."""
    cap = cv2.VideoCapture(src_mp4)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)  # BGR
    cap.release()
    total = len(frames)
    idx = _uniform_resample_indices(total, NUM_FRAMES)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(dst_mp4, fourcc, 24, SIZE)
    for i in idx:
        f = cv2.resize(frames[i], SIZE, interpolation=cv2.INTER_CUBIC)
        writer.write(f)
    writer.release()
    return total


def sample_real_videos(n):
    """Pick n real held-out episodes spread across tasks (one per task, round-robin)."""
    rows = []
    with open(VAL_GT_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r["video"])
    # group by task (path .../<task>/video/episodeX.mp4) and round-robin for spread
    by_task = {}
    for rel in rows:
        task = rel.split("/")[2]  # robotwin_clean50/raw/<task>/video/...
        by_task.setdefault(task, []).append(rel)
    picked, tasks = [], sorted(by_task)
    ti = 0
    while len(picked) < n and tasks:
        t = tasks[ti % len(tasks)]
        if by_task[t]:
            picked.append(by_task[t].pop(0))
        else:
            tasks.remove(t)
            continue
        ti += 1
    return [os.path.join(DATA_DIR, p) for p in picked]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    FlowScore = load_flow_score_cls()
    args = edict({
        "model": RAFT_CKPT,
        "small": False,
        "mixed_precision": False,
        "alternate_corr": False,
    })
    scorer = FlowScore(args, device)
    print(f"[setup] device={device}  raft={RAFT_CKPT}")

    tmpdir = tempfile.mkdtemp(prefix="flow_confirm_")

    # ---- REAL episodes resampled to 121@640x480 ----
    print(f"\n=== REAL val-GT episodes (resampled {NUM_FRAMES}f @{SIZE[0]}x{SIZE[1]}) ===")
    real_disp = []
    for src in sample_real_videos(NUM_REAL):
        name = "_".join(src.split("/")[-3:])  # task_video_episodeX.mp4
        dst = os.path.join(tmpdir, name)
        native = read_resample_write(src, dst)
        raw = scorer.infer(dst)
        disp = flow_display(raw)
        real_disp.append(disp)
        print(f"  {name:42s} native={native:4d}  raw={raw:6.3f}px  flow={disp:5.2f}")

    # ---- GENERATED step-10000 videos (already 121@640x480) ----
    print(f"\n=== GENERATED step-10000 (640x480 121f, as-is) ===")
    gen_disp = []
    for gp in sorted(glob.glob(GEN_GLOB))[:NUM_GEN]:
        raw = scorer.infer(gp)
        disp = flow_display(raw)
        gen_disp.append(disp)
        print(f"  {os.path.basename(gp):42s}              raw={raw:6.3f}px  flow={disp:5.2f}")

    print("\n=== SUMMARY (flow_score display, higher=more motion) ===")
    print(f"  REAL resampled : mean={np.mean(real_disp):.2f}  "
          f"median={np.median(real_disp):.2f}  range={min(real_disp):.2f}-{max(real_disp):.2f}  (n={len(real_disp)})")
    print(f"  GENERATED      : mean={np.mean(gen_disp):.2f}  "
          f"median={np.median(gen_disp):.2f}  range={min(gen_disp):.2f}-{max(gen_disp):.2f}  (n={len(gen_disp)})")
    print(f"  champion report flow_score = 19.63 (full 1000-ep merged: 20.43)")
    print(f"\n  Verdict: if REAL ~= GENERATED -> Flow~=20 is data/metric ceiling, NOT a bug.")


if __name__ == "__main__":
    main()
