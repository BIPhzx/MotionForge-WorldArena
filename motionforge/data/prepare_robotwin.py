"""Driver: turn downloaded RoboTwin2.0 clean_50 into a training-ready set.

Pipeline (v2 §5.0-§5.1 A, §6.2):
  extract video/+instructions/  -> decode first frames -> flow_score per episode
  -> §5.0 split (35 train / 5 val / 10 local-test per task)
  -> emit metadata_stage1.csv (train, static-filtered; prompt=seen[0] + an
     `instr` column the dataset uses to sample random seen phrasings per item)
     + metadata_val_gt.csv (val) + episodes.jsonl + split.json + summary.txt

Run:
  python -m motionforge.data.prepare_robotwin \
      --robotwin-root /data/.../RoboTwin2.0/dataset \
      --out data/robotwin_clean50
"""

import os
import re
import json
import glob
import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image

from motionforge.utils.paths import DATA_DIR
from motionforge.data.extract import extract_all, CLEAN50_ZIP, RANDOMIZED500_ZIP
from motionforge.data.filters import flow_score
from motionforge.data.metadata import (
    write_metadata_csv, assign_split, split_gt_val,
)

_EP_RE = re.compile(r"episode(\d+)")


def _ep_idx(ep_name: str) -> int:
    m = _EP_RE.search(ep_name)
    return int(m.group(1)) if m else -1


def _decode_first_frame(video_path: str, png_path: str) -> bool:
    """Save frame0 of *video_path* as RGB PNG. Returns True on success."""
    if os.path.exists(png_path):
        return True
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return False
    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(png_path)
    return True


def _seen0(instr_path: str) -> str:
    """First 'seen' instruction phrasing, or '' if unavailable."""
    if not os.path.exists(instr_path):
        return ""
    with open(instr_path, encoding="utf-8") as f:
        data = json.load(f)
    seen = data.get("seen") or []
    return seen[0] if seen else ""


def _n_frames(video_path: str) -> int:
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def _flow_worker(video_path: str) -> float:
    return flow_score(video_path)


def discover(raw_root: str):
    """Yield per-episode records from the extracted raw dir."""
    eps = []
    for task in sorted(os.listdir(raw_root)):
        vdir = os.path.join(raw_root, task, "video")
        if not os.path.isdir(vdir):
            continue
        for vp in sorted(glob.glob(os.path.join(vdir, "episode*.mp4"))):
            ep_name = os.path.splitext(os.path.basename(vp))[0]
            eps.append({
                "task": task,
                "ep_name": ep_name,
                "ep_idx": _ep_idx(ep_name),
                "key": f"{task}/{ep_name}",
                "video": vp,
                "instr": os.path.join(raw_root, task, "instructions", f"{ep_name}.json"),
            })
    return eps


def _rel(path: str) -> str:
    """Path relative to DATA_DIR (DiffSynth --dataset_base_path ./data)."""
    return os.path.relpath(path, DATA_DIR)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--robotwin-root", required=True,
                    help="dir containing per-task subdirs with aloha-agilex_*.zip")
    ap.add_argument("--variant", choices=["clean50", "randomized500"],
                    default="clean50",
                    help="which RoboTwin zip variant to extract (default clean50)")
    ap.add_argument("--out", default=os.path.join(DATA_DIR, "robotwin_clean50"),
                    help="output dataset dir (default data/robotwin_clean50)")
    ap.add_argument("--n-train", type=int, default=35, help="train episodes/task")
    ap.add_argument("--n-val", type=int, default=5, help="GT-val episodes/task")
    ap.add_argument("--static-pct", type=float, default=10.0,
                    help="drop the bottom X%% flow-score TRAIN episodes (0 disables)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--skip-extract", action="store_true")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    raw_root = os.path.join(out, "raw")
    ff_root = os.path.join(out, "first_frame")
    meta_dir = os.path.join(out, "meta")
    os.makedirs(meta_dir, exist_ok=True)

    # 1. extract video/ + instructions/
    zip_name = CLEAN50_ZIP if args.variant == "clean50" else RANDOMIZED500_ZIP
    if not args.skip_extract:
        extract_all(args.robotwin_root, raw_root, zip_name=zip_name)

    # 2. discover episodes
    eps = discover(raw_root)
    print(f"[prepare] discovered {len(eps)} episodes across "
          f"{len({e['task'] for e in eps})} tasks")

    # 3. first frames + metadata fields
    for e in eps:
        e["first_frame"] = os.path.join(ff_root, e["task"], f"{e['ep_name']}.png")
        _decode_first_frame(e["video"], e["first_frame"])
        e["prompt"] = _seen0(e["instr"])
        e["n_frames"] = _n_frames(e["video"])

    # 4. flow_score per episode (parallel)
    print(f"[prepare] computing flow_score for {len(eps)} episodes "
          f"({args.workers} workers)...")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        scores = list(ex.map(_flow_worker, [e["video"] for e in eps], chunksize=8))
    for e, s in zip(eps, scores):
        e["flow_score"] = s

    # 5. split by per-task index (§5.0)
    split_gt_val(eps, os.path.join(meta_dir, "split.json"),
                 n_train=args.n_train, n_val=args.n_val)
    for e in eps:
        e["split"] = assign_split(e["ep_idx"], args.n_train, args.n_val)

    # 6. static threshold from TRAIN flow distribution -> mark is_static
    train_scores = sorted(e["flow_score"] for e in eps if e["split"] == "train")
    if args.static_pct > 0 and train_scores:
        thr = float(np.percentile(train_scores, args.static_pct))
    else:
        thr = -1.0  # disabled: nothing is static
    for e in eps:
        # only drop within the train split; val/test are never filtered
        e["is_static"] = (e["split"] == "train" and e["flow_score"] < thr)

    # 7. write episodes.jsonl
    with open(os.path.join(meta_dir, "episodes.jsonl"), "w", encoding="utf-8") as f:
        for e in eps:
            f.write(json.dumps({
                "key": e["key"], "task": e["task"], "ep_idx": e["ep_idx"],
                "video": _rel(e["video"]), "first_frame": _rel(e["first_frame"]),
                "prompt": e["prompt"], "n_frames": e["n_frames"],
                "flow_score": round(e["flow_score"], 5),
                "split": e["split"], "is_static": e["is_static"],
            }) + "\n")

    # 8. stage-1 train CSV (non-static, non-empty prompt) + val CSV
    def _rows(predicate):
        return [{"image": _rel(e["first_frame"]), "video": _rel(e["video"]),
                 "prompt": e["prompt"], "instr": _rel(e["instr"])}
                for e in eps if predicate(e) and e["prompt"]]

    train_rows = _rows(lambda e: e["split"] == "train" and not e["is_static"])
    val_rows = _rows(lambda e: e["split"] == "val")
    write_metadata_csv(train_rows, os.path.join(meta_dir, "metadata_stage1.csv"))
    write_metadata_csv(val_rows, os.path.join(meta_dir, "metadata_val_gt.csv"))

    # 9. summary
    counts = {s: sum(1 for e in eps if e["split"] == s) for s in ("train", "val", "test")}
    n_static = sum(1 for e in eps if e["is_static"])
    n_noprompt = sum(1 for e in eps if not e["prompt"])
    hist, edges = np.histogram([e["flow_score"] for e in eps], bins=10)
    lines = [
        f"episodes: {len(eps)}  tasks: {len({e['task'] for e in eps})}",
        f"split (per-task {args.n_train}/{args.n_val}/rest): "
        f"train={counts['train']} val={counts['val']} test={counts['test']}",
        f"static threshold (train p{args.static_pct:g}): {thr:.4f}  dropped={n_static}",
        f"episodes with empty prompt: {n_noprompt}",
        f"metadata_stage1.csv rows: {len(train_rows)}   metadata_val_gt.csv rows: {len(val_rows)}",
        "flow_score histogram:",
    ]
    for i in range(len(hist)):
        lines.append(f"  [{edges[i]:6.3f},{edges[i+1]:6.3f})  {hist[i]:5d}")
    summary = "\n".join(lines)
    with open(os.path.join(meta_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)
    print(f"\n[prepare] wrote outputs under {out}")


if __name__ == "__main__":
    main()
