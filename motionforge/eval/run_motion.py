"""CLI: score videos on the Motion metrics and (optionally) apply the red line.

Examples
--------
# Score a checkpoint's generated videos, save the report:
python -m motionforge.eval.run_motion --videos outputs/eval/stage1_test --out report.json

# Establish the raw-Wan2.2 baseline:
python -m motionforge.eval.run_motion --videos outputs/eval/raw_test \
    --save-baseline outputs/eval/baseline_motion.json

# Gate a checkpoint against the baseline (non-zero exit on FAIL → CI/early-stop):
python -m motionforge.eval.run_motion --videos outputs/eval/stage1_test \
    --baseline outputs/eval/baseline_motion.json --out report.json
"""

import os
import sys
import glob
import json
import argparse

import motionforge  # noqa: F401
from motionforge.eval._worldarena import DEFAULT_RAFT_CKPT, DEFAULT_VFIMAMBA_CKPT
from motionforge.eval.motion import MotionScorer
from motionforge.eval import redline as rl

_VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


def _collect_videos(spec: str):
    if os.path.isdir(spec):
        out = []
        for ext in _VIDEO_EXTS:
            out += glob.glob(os.path.join(spec, f"**/*{ext}"), recursive=True)
        return sorted(out)
    return sorted(glob.glob(spec))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, help="dir (recursive) or glob of videos")
    ap.add_argument("--raft-ckpt", default=DEFAULT_RAFT_CKPT)
    ap.add_argument("--vfimamba-ckpt", default=DEFAULT_VFIMAMBA_CKPT)
    ap.add_argument("--no-smoothness", action="store_true",
                    help="skip Motion Smoothness (flow + dynamic only)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="write per-video + aggregate JSON report")
    ap.add_argument("--baseline", default=None, help="baseline JSON → apply red line")
    ap.add_argument("--save-baseline", default=None, help="write this run's aggregate as baseline")
    ap.add_argument("--tol", type=float, default=0.0, help="red-line fractional slack")
    args = ap.parse_args()

    videos = _collect_videos(args.videos)
    if not videos:
        sys.exit(f"no videos found at {args.videos}")

    # Multi-GPU sharding via accelerate: each rank scores videos[rank::N], then
    # we gather to rank 0. Works single-process too (run with plain `python -m`).
    # Launch sharded with: accelerate launch --num_processes N -m motionforge.eval.run_motion ...
    import numpy as np
    from tqdm import tqdm
    from accelerate import Accelerator
    from accelerate.utils import gather_object
    from motionforge.eval.motion import MOTION_METRICS

    acc = Accelerator()
    my_videos = videos[acc.process_index::acc.num_processes]
    if acc.is_main_process:
        print(f"[run_motion] scoring {len(videos)} videos across "
              f"{acc.num_processes} process(es)...")

    scorer = MotionScorer(
        raft_ckpt=args.raft_ckpt,
        vfimamba_ckpt=args.vfimamba_ckpt,
        device=str(acc.device),
        with_smoothness=not args.no_smoothness,
    )
    local_rows = [
        {"video_path": p, **scorer.score_motion(p)}
        for p in tqdm(my_videos, desc=f"score[{acc.process_index}]",
                      disable=not acc.is_local_main_process)
    ]
    rows = gather_object(local_rows)  # collective: all ranks must call

    if not acc.is_main_process:
        return

    rows = sorted(rows, key=lambda r: r["video_path"])
    aggregate = {}
    for m in MOTION_METRICS:
        vals = [r[m] for r in rows if r.get(m) is not None and np.isfinite(r[m])]
        aggregate[m] = float(np.mean(vals)) if vals else float("nan")
    print("[run_motion] aggregate:",
          json.dumps({k: round(v, 5) for k, v in aggregate.items()}))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"aggregate": aggregate, "per_video": rows}, f, indent=2)
        print(f"[run_motion] report → {args.out}")

    if args.save_baseline:
        rl.save_baseline(aggregate, args.save_baseline)
        print(f"[run_motion] baseline → {args.save_baseline}")

    if args.baseline:
        verdict = rl.check(aggregate, rl.load_baseline(args.baseline), tol=args.tol)
        print(rl.format_verdict(verdict))
        if not verdict["pass"]:
            sys.exit(1)  # red line tripped → non-zero for early-stop/CI


if __name__ == "__main__":
    main()
