#!/usr/bin/env python3
"""将 summary.json 对齐 WorldArena Track_1 官方 instructions / first_frame，并生成官方命名 symlink。"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import yaml

EP_RE = re.compile(r"episode(\d+)", re.I)
TASK = "fixed_scene_task"


def load_paths() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "config" / "paths.yaml"
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def episode_of(item: dict) -> int | None:
    for key in ("gt_path", "image"):
        m = EP_RE.search(str(item.get(key, "")))
        if m:
            return int(m.group(1))
    return None


def load_official_instruction(official_root: Path, ep: int) -> str:
    p = official_root / "instructions" / TASK / f"episode{ep}.json"
    if not p.is_file():
        raise FileNotFoundError(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    text = data.get("instruction") or data.get("instruction_1") or ""
    if not text.strip():
        raise ValueError(f"empty instruction in {p}")
    return text.strip()


def official_first_frame(official_root: Path, ep: int) -> Path:
    p = official_root / "first_frame" / TASK / f"episode{ep}.png"
    if not p.is_file():
        raise FileNotFoundError(p)
    return p.resolve()


def find_source_video(video_dir: Path, ep: int) -> Path | None:
    for name in (
        f"{TASK}_episode{ep}.mp4",
        f"episode{ep}.mp4",
        f"{TASK}_episode{ep}_generated.mp4",
    ):
        p = video_dir / name
        if p.is_file():
            return p.resolve()
    return None


def patch_summary(
    eval_root: Path,
    official_root: Path,
    *,
    video_dir: Path | None = None,
) -> dict:
    summary_path = eval_root / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"Missing {summary_path}")

    summary: list[dict] = json.loads(summary_path.read_text(encoding="utf-8"))
    video_dir = video_dir or Path(
        json.loads((eval_root / "prepare_meta.json").read_text()).get("video_dir", eval_root / "gen_symlinks")
    )
    video_dir = video_dir.resolve()

    symlink_dir = eval_root / "gen_symlinks"
    official_link_dir = eval_root / "gen_symlinks_official"
    if official_link_dir.exists():
        shutil.rmtree(official_link_dir)
    official_link_dir.mkdir(parents=True, exist_ok=True)

    updated = 0
    missing_inst: list[int] = []
    missing_video: list[int] = []

    for item in summary:
        ep = episode_of(item)
        if ep is None:
            continue
        try:
            inst = load_official_instruction(official_root, ep)
            ff = official_first_frame(official_root, ep)
        except (FileNotFoundError, ValueError):
            missing_inst.append(ep)
            continue

        item["prompt"] = [inst]
        item["image"] = str(ff)
        updated += 1

        src = find_source_video(video_dir, ep)
        if src is None:
            src = find_source_video(symlink_dir, ep)
        if src is None:
            missing_video.append(ep)
            continue

        # 官方 VLM_judge 期望 episode{N}.mp4
        dst = official_link_dir / f"episode{ep}.mp4"
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(src, dst)

    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    meta_path = eval_root / "prepare_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    meta.update(
        {
            "official_dataset_root": str(official_root.resolve()),
            "gen_symlinks_official": str(official_link_dir.resolve()),
            "summary_patched_official": True,
        }
    )
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "summary": str(summary_path),
        "official_links": str(official_link_dir),
        "updated": updated,
        "missing_instruction": missing_inst[:10],
        "missing_video": missing_video[:10],
        "link_count": len(list(official_link_dir.glob("*.mp4"))),
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--official-root", type=Path, default=None)
    ap.add_argument("--video-dir", type=Path, default=None)
    args = ap.parse_args()

    paths = load_paths()
    official_root = (args.official_root or Path(paths["official_dataset_root"])).resolve()
    report = patch_summary(args.eval_root.resolve(), official_root, video_dir=args.video_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
