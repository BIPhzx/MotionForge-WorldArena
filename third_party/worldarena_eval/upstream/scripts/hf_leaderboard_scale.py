#!/usr/bin/env python3
"""
Apply the same per-metric scalar scaling as the WorldArena HF Space leaderboard.

Source: Hugging Face Space `WorldArena/WorldArena` -> `src/data_loader.py`
`DataLoader._process_data` for Track1 **basic** metrics (each column processed independently).

Rules (per scalar, matching one-row DataFrame logic):
  - if value < 0  -> 0.0
  - if 0 <= value <= 1 -> round(value * 100, 2)
  - if value > 100 -> round(value, 2)
  - else (1, 100] -> round(value, 2)

Public submissions sometimes store **raw dataset means** in JSON (`generated_results.json` [0]);
sometimes store **0~1** numbers (often per-video normalized means). Both branches are reported
when both numbers are available.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple


def apply_hf_track1_basic_metric_display(value: float) -> float:
    """Mirror `DataLoader._process_data` for a single Track1 basic metric value."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return float("nan")
    v = float(value)
    if v < 0:
        return 0.0
    if 0.0 <= v <= 1.0:
        return round(v * 100.0, 2)
    if v > 100.0:
        return round(v, 2)
    return round(v, 2)


def _mean_per_video_field(video_list: List[dict], field: str) -> Optional[float]:
    vals: List[float] = []
    for item in video_list:
        if isinstance(item, dict) and field in item:
            vals.append(float(item[field]))
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _parse_dimension_block(block: Any) -> Tuple[Optional[float], Optional[float]]:
    """
    `generated_results.json` format: [avg, [ {video_results, video_results_normalized?}, ... ]]
    """
    if not isinstance(block, list) or len(block) < 1:
        return None, None
    agg = block[0]
    agg_f: Optional[float] = float(agg) if isinstance(agg, (int, float)) else None

    norm_mean: Optional[float] = None
    if len(block) >= 2 and isinstance(block[1], list):
        norm_mean = _mean_per_video_field(block[1], "video_results_normalized")
        if norm_mean is None:
            norm_mean = _mean_per_video_field(block[1], "video_results")

    return agg_f, norm_mean


def build_report(results: Dict[str, Any]) -> Dict[str, Any]:
    rows: Dict[str, Any] = {}
    for key, block in sorted(results.items()):
        if key.startswith("_") or not isinstance(block, list):
            continue
        agg, norm_mean = _parse_dimension_block(block)
        if agg is None and norm_mean is None:
            continue

        entry: Dict[str, Any] = {
            "aggregate_mean": agg,
            "mean_per_video_normalized": norm_mean,
        }
        if agg is not None:
            entry["hf_display_if_json_stores_aggregate_mean"] = apply_hf_track1_basic_metric_display(
                agg
            )
        if norm_mean is not None:
            entry["hf_display_if_json_stores_mean_of_unit_interval_scores"] = (
                apply_hf_track1_basic_metric_display(norm_mean)
            )

        rows[key] = entry

    return {
        "description": (
            "HF Space applies these rules per basic metric column. "
            "If the submitted number is in [0,1], the table shows value*100; "
            "if it is in (1,100], it is shown rounded (no multiply). "
            "Use hf_display_if_json_stores_aggregate_mean when your submission uses raw [0]; "
            "use hf_display_if_json_stores_mean_of_unit_interval_scores when you submit 0~1 means."
        ),
        "metrics": rows,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "results_json",
        nargs="?",
        default=os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "output",
            "generated_results.json",
        ),
        help="Path to generated_results.json",
    )
    p.add_argument(
        "-o",
        "--output",
        default="",
        help="Output JSON path (default: <input>_hf_leaderboard_display.json)",
    )
    args = p.parse_args()

    in_path = os.path.abspath(args.results_json)
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    report = build_report(data)
    out_path = args.output.strip()
    if not out_path:
        root, _ext = os.path.splitext(in_path)
        out_path = f"{root}_hf_leaderboard_display.json"

    report["input"] = in_path
    report["output"] = os.path.abspath(out_path)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
