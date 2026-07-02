"""Bridge: lay out the local GT-val split as a generate.py input dir.

``generate.py`` consumes the WorldArena test layout via ``RawFirstFrameDataset``:
    {dir}/first_frame/fixed_scene_task/episodeNNNN.png
    {dir}/instructions/fixed_scene_task/episodeNNNN.json   # {"instruction": ...}
Filenames must start with ``episode`` (the dataset globs ``episode*.png``) and be
unique — but our val episodes collide across tasks (every task has episode45-49).
So we assign global ids ``episode0000..`` and write ``index.json`` mapping each id
back to (task, episode, GT video) for later GT-dependent scoring. Motion metrics
(the red line) are GT-free, so the ids are only bookkeeping there.
"""

import os
import json
import argparse

import motionforge  # noqa: F401
from motionforge.utils.paths import DATA_DIR

DEFAULT_EPISODES = os.path.join(DATA_DIR, "robotwin_clean50", "meta", "episodes.jsonl")


def build(episodes_jsonl: str, out_dir: str, split: str) -> int:
    rows = [json.loads(l) for l in open(episodes_jsonl, encoding="utf-8")]
    rows = sorted((r for r in rows if r["split"] == split), key=lambda r: r["key"])

    ff_dir = os.path.join(out_dir, "first_frame", "fixed_scene_task")
    in_dir = os.path.join(out_dir, "instructions", "fixed_scene_task")
    os.makedirs(ff_dir, exist_ok=True)
    os.makedirs(in_dir, exist_ok=True)

    index = {}
    for i, r in enumerate(rows):
        uid = f"episode{i:04d}"
        src_png = os.path.join(DATA_DIR, r["first_frame"])
        dst_png = os.path.join(ff_dir, f"{uid}.png")
        if os.path.lexists(dst_png):
            os.remove(dst_png)
        os.symlink(os.path.abspath(src_png), dst_png)

        with open(os.path.join(in_dir, f"{uid}.json"), "w", encoding="utf-8") as f:
            json.dump({"instruction": r["prompt"]}, f, ensure_ascii=False)

        index[uid] = {
            "key": r["key"], "task": r["task"], "ep_name": r["key"].split("/")[1],
            "gt_video": r["video"], "prompt": r["prompt"],
        }

    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)
    print(f"[build_val_inputs] {len(index)} {split} episodes -> {out_dir}")
    return len(index)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes-jsonl", default=DEFAULT_EPISODES)
    ap.add_argument("--out", default=os.path.join(DATA_DIR, "robotwin_clean50", "val_infer"))
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    args = ap.parse_args()
    build(args.episodes_jsonl, args.out, args.split)


if __name__ == "__main__":
    main()
