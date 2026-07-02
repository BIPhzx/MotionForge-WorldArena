"""MotionForge — WorldArena Track-1 (Wan2.2-TI2V-5B + DiffSynth LoRA).

Importing this package wires up the third-party code we depend on so that
``import diffsynth`` and the official WorldArena motion metrics resolve to the
*vendored* copies under ``third_party/`` — the versions whose signatures we
verified, per the CLAUDE.md rule "不凭记忆写 Wan/DiffSynth API".

Resolution is **vendored-first with a fallback to the upstream checkouts under
``refs/``**, so the repo keeps working both before and after ``refs/`` is
deleted. Everything we actually import lives in ``third_party/``; ``refs/`` is
only the original read-only upstream and can be removed once vendored.
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THIRD_PARTY_ROOT = os.path.join(REPO_ROOT, "third_party")

# Legacy upstream checkouts (deleted once everything is vendored under third_party/).
FLOWWAM_ROOT = os.path.join(REPO_ROOT, "refs", "FlowWAM_WorldArena")
WORLDARENA_ROOT = os.path.join(REPO_ROOT, "refs", "WorldArena")


def _first_dir(*candidates):
    for c in candidates:
        if c and os.path.isdir(c):
            return c
    return None


def _first_file(*candidates):
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


# Parent dir that makes ``import diffsynth`` resolve: third_party/ (vendored) or
# refs/FlowWAM_WorldArena/ (upstream). We put the parent on sys.path, not the
# package dir itself.
_DIFFSYNTH_PARENT = _first_dir(
    THIRD_PARTY_ROOT if os.path.isdir(os.path.join(THIRD_PARTY_ROOT, "diffsynth")) else None,
    FLOWWAM_ROOT,
)
if _DIFFSYNTH_PARENT and _DIFFSYNTH_PARENT not in sys.path:
    sys.path.insert(0, _DIFFSYNTH_PARENT)

# Dir that *contains* the ``WorldArena`` metrics package (see eval/_worldarena.py).
WORLDARENA_METRICS_ROOT = _first_dir(
    os.path.join(THIRD_PARTY_ROOT, "worldarena_metrics"),
    os.path.join(WORLDARENA_ROOT, "video_quality"),
)

# Submission packer reused as-is.
GENERATE_SUMMARY_PY = _first_file(
    os.path.join(THIRD_PARTY_ROOT, "flowwam", "generate_summary.py"),
    os.path.join(FLOWWAM_ROOT, "inference", "generate_summary.py"),
)

__all__ = [
    "REPO_ROOT",
    "THIRD_PARTY_ROOT",
    "FLOWWAM_ROOT",
    "WORLDARENA_ROOT",
    "WORLDARENA_METRICS_ROOT",
    "GENERATE_SUMMARY_PY",
]
