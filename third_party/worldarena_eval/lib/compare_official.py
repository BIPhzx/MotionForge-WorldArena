#!/usr/bin/env python3
"""对比自评 aggregate 与官方 wow_EWMScore_results.json。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OFFICIAL = PKG_ROOT / "worldarena_result" / "wow_EWMScore_results.json"

# 官方 EWM JSON 键名 → aggregate 字段名
OFFICIAL_TO_AGG: dict[str, str] = {
    "Image Quality": "image_quality",
    "Aesthetic Quality": "aesthetic_quality",
    "JEPA Similarity": "jepa_similarity",
    "Dynamic Degree": "dynamic_degree",
    "Flow Score": "flow_score",
    "Motion Smoothness": "motion_smoothness",
    "Subject Consistency": "subject_consistency",
    "Background Consistency": "background_consistency",
    "Photometric Consistency": "photometric_consistency",
    "Interaction Quality": "interaction_quality",
    "Trajectory Accuracy": "trajectory_accuracy",
    "Depth Accuracy": "depth_accuracy",
    "Perspectivity": "perspectivity",
    "Instruction Following": "instruction_following",
    "Semantic Alignment": "semantic_alignment",
}

LABELS: dict[str, str] = {
    "image_quality": "image_quality / 图像清晰度",
    "aesthetic_quality": "aesthetic_quality / 画面观感",
    "jepa_similarity": "JEPA Similarity / 内容还原度",
    "dynamic_degree": "dynamic_degree / 视频抖动程度",
    "flow_score": "flow_score / 相邻帧合理性",
    "motion_smoothness": "Motion Smoothness / 运动轨迹平滑度",
    "subject_consistency": "subject_consistency / 主体一致性",
    "background_consistency": "background_consistency / 背景一致性",
    "photometric_consistency": "photometric_consistency / 光度一致性",
    "interaction_quality": "Interaction Quality / 物体交互合理度",
    "trajectory_accuracy": "Trajectory Accuracy / 运动轨迹合理度",
    "depth_accuracy": "Depth Accuracy / 深度估计准确度",
    "perspectivity": "Perspectivity / 透视关系准确度",
    "instruction_following": "Instruction Following / 动作执行是否正确",
    "semantic_alignment": "Semantic Alignment / 生成内容是否符合指令",
}


def load_official(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    metrics = data.get("Metrics") or {}
    out: dict[str, float] = {}
    for off_key, agg_key in OFFICIAL_TO_AGG.items():
        val = metrics.get(off_key)
        if isinstance(val, (int, float)):
            out[agg_key] = float(val)
    return out


def load_self(report_path: Path) -> dict[str, float]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    return dict(data.get("metrics", {}).get("aggregate") or {})


def compare(
    official: dict[str, float],
    self_vals: dict[str, float],
    *,
    tol: float = 0.01,
) -> list[dict]:
    rows: list[dict] = []
    for agg_key in OFFICIAL_TO_AGG.values():
        off = official.get(agg_key)
        self_v = self_vals.get(agg_key)
        off_disp = round(off * 100, 2) if off is not None else None
        self_disp = round(self_v * 100, 2) if self_v is not None else None
        if off_disp is not None and self_disp is not None:
            delta = round(self_disp - off_disp, 2)
            ok = abs(delta) <= tol * 100
        elif self_disp is None:
            delta = None
            ok = False
        else:
            delta = None
            ok = False
        rows.append(
            {
                "metric": agg_key,
                "label": LABELS.get(agg_key, agg_key),
                "official_display": off_disp,
                "self_display": self_disp,
                "delta": delta,
                "within_1pt": ok,
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True, help="plan_eval_report.json")
    ap.add_argument("--official", type=Path, default=DEFAULT_OFFICIAL)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--tol", type=float, default=0.01, help="容差（0~1 尺度，默认 0.01=1 分）")
    args = ap.parse_args()

    official = load_official(args.official.resolve())
    self_vals = load_self(args.report.resolve())
    rows = compare(official, self_vals, tol=args.tol)

    n_ok = sum(1 for r in rows if r["within_1pt"])
    n_missing = sum(1 for r in rows if r["self_display"] is None)
    n_bad = sum(
        1
        for r in rows
        if r["self_display"] is not None and r["official_display"] is not None and not r["within_1pt"]
    )

    out = {
        "official_ref": str(args.official.resolve()),
        "report": str(args.report.resolve()),
        "tolerance_display_pts": args.tol * 100,
        "summary": {
            "within_1pt": n_ok,
            "missing_self": n_missing,
            "over_tolerance": n_bad,
            "total": len(rows),
        },
        "rows": rows,
    }

    text = json.dumps(out, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {args.out}")
    print(text)


if __name__ == "__main__":
    main()
