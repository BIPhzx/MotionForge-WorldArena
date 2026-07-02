"""Import shim for the official WorldArena video_quality metrics.

CLAUDE.md: reuse the official WorldArena metric implementations, never
re-implement. The three motion metrics are vendored under third_party/.
This puts the official package (and its vendored third_party RAFT / VFIMamba) on
sys.path and exposes lazy class getters, so a broken heavy dependency (e.g.
VFIMamba needing mamba_ssm) degrades to flow+dynamic instead of breaking import.
"""

import os
import sys
import types

import motionforge  # noqa: F401 — REPO_ROOT / WORLDARENA_METRICS_ROOT

# Dir that contains the WorldArena/ metrics package: third_party/worldarena_metrics
# (vendored) or refs/WorldArena/video_quality (upstream), resolved in motionforge.
_VQ_ROOT = motionforge.WORLDARENA_METRICS_ROOT
_PKG_ROOT = os.path.join(_VQ_ROOT, "WorldArena") if _VQ_ROOT else ""
_THIRD_PARTY = os.path.join(_PKG_ROOT, "third_party") if _PKG_ROOT else ""

# Default weight locations (see fetch_weights.sh).
EVAL_MODELS_DIR = os.path.join(motionforge.REPO_ROOT, "models", "eval")
DEFAULT_RAFT_CKPT = os.path.join(EVAL_MODELS_DIR, "raft-things.pth")
DEFAULT_VFIMAMBA_CKPT = os.path.join(EVAL_MODELS_DIR, "VFIMamba.pkl")


def _ensure_on_path():
    """Make the official metric submodules importable.

    Besides adding video_quality + third_party to sys.path, we **bypass**
    ``WorldArena/__init__.py`` — it eagerly imports all 15 metrics (trajectory→
    scipy, depth→depth-anything, semantic→qwen-vl, …), which we don't need. We
    pre-register a bare ``WorldArena`` package object with ``__path__`` so the
    submodules' relative imports resolve while ``__init__.py`` never runs.
    """
    for p in (_VQ_ROOT, _THIRD_PARTY):
        if os.path.isdir(p) and p not in sys.path: # type: ignore
            sys.path.insert(0, p) # type: ignore
    if "WorldArena" not in sys.modules:
        pkg = types.ModuleType("WorldArena")
        pkg.__path__ = [_PKG_ROOT]
        pkg.__package__ = "WorldArena"
        sys.modules["WorldArena"] = pkg


def get_flow_score_cls():
    _ensure_on_path()
    from WorldArena.flow_score import FlowScore  # noqa: WPS433
    return FlowScore


def get_dynamic_degree_cls():
    _ensure_on_path()
    from WorldArena.dynamic_degree import DynamicDegree  # noqa: WPS433
    return DynamicDegree


def get_motion_smoothness_cls():
    """May raise ImportError (VFIMamba / mamba_ssm) — callers must handle it."""
    _ensure_on_path()
    from WorldArena.motion_smoothness_metrics import MotionSmoothnessMetric  # noqa: WPS433
    return MotionSmoothnessMetric
