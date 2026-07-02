"""Canonical project paths and run-directory helpers.

Single source of truth for where weights, data, checkpoints and outputs live,
so no module hardcodes a relative path.
"""

import os

from motionforge import (  # re-export
    REPO_ROOT,
    FLOWWAM_ROOT,
    WORLDARENA_ROOT,
    GENERATE_SUMMARY_PY,
)

MODELS_DIR = os.path.join(REPO_ROOT, "models")     # downloaded weights
DATA_DIR = os.path.join(REPO_ROOT, "data")         # datasets + metadata
CKPT_DIR = os.path.join(REPO_ROOT, "ckpt")         # trained LoRA checkpoints
OUTPUTS_DIR = os.path.join(REPO_ROOT, "outputs")   # generations + eval results
CONFIGS_DIR = os.path.join(REPO_ROOT, "configs")

# GENERATE_SUMMARY_PY (vendored submission packer) is resolved in motionforge/__init__.py.

__all__ = [
    "REPO_ROOT", "FLOWWAM_ROOT", "WORLDARENA_ROOT",
    "MODELS_DIR", "DATA_DIR", "CKPT_DIR", "OUTPUTS_DIR", "CONFIGS_DIR",
    "GENERATE_SUMMARY_PY",
    "submission_dir", "eval_dir",
]


def submission_dir(run_id: str) -> str:
    """Directory for one submission run: outputs/submissions/<run_id>/."""
    return os.path.join(OUTPUTS_DIR, "submissions", run_id)


def eval_dir(run_id: str) -> str:
    """Directory for one offline-eval run: outputs/eval/<run_id>/."""
    return os.path.join(OUTPUTS_DIR, "eval", run_id)
