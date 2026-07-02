#!/usr/bin/env python3
"""汇总 no_gt evaluate + VLM 为 plan_eval_report.json。"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

from official_metrics import (  # noqa: E402
    SCHEMA,
    SPEC_REF,
    VLM_CODE_TO_OFFICIAL,
    leaderboard_block,
    mean_over_episodes,
    to_official_name,
    ALL_OFFICIAL,
)

EP_RE = re.compile(r"episode(\d+)", re.I)


def episode_from_path(path: str) -> int | None:
    m = EP_RE.search(path)
    return int(m.group(1)) if m else None


def parse_no_gt(results_path: Path) -> dict:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    per_episode: dict[str, dict[str, float]] = {}
    for metric, payload in data.items():
        if not isinstance(payload, list) or len(payload) < 2:
            continue
        name = to_official_name(metric)
        if name not in ALL_OFFICIAL:
            continue
        for item in payload[1]:
            if not isinstance(item, dict):
                continue
            ep = episode_from_path(item.get("video_path", ""))
            if ep is None:
                continue
            key = str(ep)
            per_episode.setdefault(key, {})
            val = item.get("video_results_normalized", item.get("video_results"))
            if isinstance(val, (int, float)):
                per_episode[key][name] = float(val)
    agg = mean_over_episodes(per_episode)
    return {"aggregate": agg, "leaderboard_display": leaderboard_block(agg), "per_episode": per_episode}


def _vlm_norm_score(metric_obj: dict) -> float | None:
    """与官方 VLM_judge.normalize_metrics 一致：score / 5 → [0, 1]。"""
    if not isinstance(metric_obj, dict):
        return None
    if isinstance(metric_obj.get("score_normalized"), (int, float)):
        return max(0.0, min(1.0, float(metric_obj["score_normalized"])))
    score = metric_obj.get("score")
    if isinstance(score, (int, float)):
        return max(0.0, min(1.0, float(score) / 5.0))
    return None


def parse_vlm(vlm_path: Path) -> dict:
    data = json.loads(vlm_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        return {"error": "bad vlm format"}

    per_episode: dict[str, dict[str, float]] = {}
    sums: dict[str, list[float]] = {v: [] for v in VLM_CODE_TO_OFFICIAL.values()}

    for item in data:
        ep = episode_from_path(item.get("video", ""))
        if ep is None:
            continue
        metrics = item.get("metrics") or {}
        row: dict[str, float] = {}
        for code, official in VLM_CODE_TO_OFFICIAL.items():
            m = metrics.get(code) or metrics.get(official)
            norm = _vlm_norm_score(m if isinstance(m, dict) else {})
            if norm is None:
                continue
            row[official] = norm
            sums[official].append(norm)
        if row:
            per_episode[str(ep)] = row

    agg = {k: (sum(v) / len(v) if v else float("nan")) for k, v in sums.items()}
    return {
        "aggregate": agg,
        "leaderboard_display": leaderboard_block(agg),
        "per_episode": per_episode,
        "source": str(vlm_path),
    }


def parse_jepa(eval_root: Path) -> dict[str, float] | None:
    """读取 with_gt/run_jepa.sh 输出的全局 JEPA 分（0~1）。"""
    for cand in (
        eval_root / "results" / "jepa_similarity.json",
        eval_root / "results_jepa" / "jepa_score.json",
        eval_root / "results_jepa" / "score.json",
        eval_root / "results_jepa" / "results.json",
    ):
        if not cand.is_file():
            continue
        data = json.loads(cand.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("score"), (int, float)):
            return {"jepa_similarity": float(data["score"])}
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", type=Path, required=True)
    args = ap.parse_args()
    root = args.eval_root.resolve()
    results_dir = root / "results"
    no_gt_path = results_dir / "generated_results.json"
    if not no_gt_path.is_file():
        raise SystemExit(f"Missing {no_gt_path}")

    no_gt = parse_no_gt(no_gt_path)
    vlm_path = None
    for cand in sorted((root / "results_vlm").rglob("*_summary_val_all_official_intern.json")):
        vlm_path = cand
    if vlm_path is None:
        for cand in sorted((root / "results_vlm").rglob("*_summary_val_all_intern.json")):
            vlm_path = cand
    vlm = parse_vlm(vlm_path) if vlm_path else None

    report = {
        "schema": SCHEMA,
        "spec_ref": SPEC_REF,
        "model": "wow_gen",
        "eval_root": str(root),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "no_gt": no_gt,
        "vlm": vlm,
        "metrics": {
            "aggregate": dict(no_gt.get("aggregate") or {}),
            "leaderboard_display": dict(no_gt.get("leaderboard_display") or {}),
            "per_episode": dict(no_gt.get("per_episode") or {}),
        },
    }
    if vlm and vlm.get("aggregate"):
        report["metrics"]["aggregate"].update(vlm["aggregate"])
        report["metrics"]["leaderboard_display"].update(vlm.get("leaderboard_display") or {})
        for ep, row in (vlm.get("per_episode") or {}).items():
            report["metrics"]["per_episode"].setdefault(ep, {}).update(row)

    jepa = parse_jepa(root)
    if jepa:
        report["with_gt"] = {"jepa": jepa}
        report["metrics"]["aggregate"].update(jepa)
        report["metrics"]["leaderboard_display"].update(leaderboard_block(jepa))

    out = root / "plan_eval_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(out), "aggregate": report["metrics"]["aggregate"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
