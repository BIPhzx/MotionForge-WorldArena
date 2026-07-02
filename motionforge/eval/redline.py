"""Motion red-line gate (v2 §6.2).

The #1 risk is motion collapse: training on slow RoboTwin episodes washes out
Wan2.2's dynamics (Flow Score / Dynamic Degree crash → becomes GE #23). After
each checkpoint we score the val set and compare to the raw-Wan2.2 baseline; if
Flow or Dynamic drops below it, the checkpoint is rejected (early-stop / roll
back). This is a relative gate on raw metric values — no normalization needed.
"""

import json
from typing import Dict, List

from motionforge.eval.motion import REDLINE_METRICS


def save_baseline(aggregate: Dict[str, float], path: str) -> None:
    """Persist a raw-Wan2.2 aggregate as the red-line baseline."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(aggregate, f, indent=2)


def load_baseline(path: str) -> Dict[str, float]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check(
    candidate: Dict[str, float],
    baseline: Dict[str, float],
    tol: float = 0.0,
    metrics: List[str] = REDLINE_METRICS,
) -> Dict:
    """Compare a candidate aggregate to the baseline.

    FAIL if any gating metric falls below ``baseline*(1-tol)``. ``tol`` is the
    allowed fractional slack (e.g. 0.02 = tolerate a 2% dip). Returns a verdict
    dict with per-metric deltas and the list of metrics that failed.
    """
    deltas, failed = {}, []
    for m in metrics:
        base = baseline.get(m)
        cand = candidate.get(m)
        if base is None or cand is None:
            continue
        threshold = base * (1.0 - tol)
        deltas[m] = {
            "candidate": cand,
            "baseline": base,
            "abs_delta": cand - base,
            "rel_delta": (cand - base) / base if base else float("nan"),
            "threshold": threshold,
            "ok": cand >= threshold,
        }
        if cand < threshold:
            failed.append(m)
    return {"pass": len(failed) == 0, "failed": failed, "deltas": deltas}


def format_verdict(verdict: Dict) -> str:
    lines = [f"RED-LINE: {'PASS ✅' if verdict['pass'] else 'FAIL ❌'}"]
    for m, d in verdict["deltas"].items():
        mark = "ok" if d["ok"] else "BELOW"
        lines.append(
            f"  {m:16s} {d['candidate']:.4f} vs base {d['baseline']:.4f} "
            f"({d['rel_delta']:+.1%}) [{mark}]"
        )
    return "\n".join(lines)
