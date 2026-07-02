"""Submission packaging — wraps the vendored FlowWAM packer (reused as-is).

generate_summary.py scans {eval_dir}/{model_name}_test/episode*.mp4 and writes
summary.json (gt_path / image / prompt per episode). Single instruction variant
is fine and missing GT does not error.
"""

import subprocess
import sys

from motionforge.utils.paths import GENERATE_SUMMARY_PY


def package_submission(eval_dir: str, test_dataset_dir: str, model_name: str) -> str:
    """Run generate_summary.py and return the path to summary.json."""
    subprocess.run(
        [
            sys.executable, GENERATE_SUMMARY_PY, # type: ignore
            "--eval_dir", eval_dir,
            "--test_dataset_dir", test_dataset_dir,
            "--model_name", model_name,
        ],
        check=True,
    ) # type: ignore
    import os
    return os.path.join(eval_dir, "summary.json")
