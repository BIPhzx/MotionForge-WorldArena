"""Selective extraction of RoboTwin2.0 zips (v2 §5.1 A).

The downloaded ``RoboTwin2.0/`` tree is root-owned (no passwordless sudo), so we
cannot unzip in place. For video SFT we only need the per-episode ``video/``
(head_camera mp4 ≈ the hdf5 head stream) and ``instructions/`` — vs the much
larger hdf5/_traj_data we skip. This reads the root-owned zips and extracts the
needed members into a workspace-owned output dir.

Two variants share the identical internal layout (``<prefix>/{video,instructions,
data,_traj_data}/episodeN.*``), differing only by the zip name and episode count:
  - ``aloha-agilex_clean_50.zip``       — 50 episodes/task (the original set)
  - ``aloha-agilex_randomized_500.zip`` — 500 episodes/task (domain-randomized)
"""

import os
import glob
import zipfile
from typing import List, Optional

CLEAN50_ZIP = "aloha-agilex_clean_50.zip"
RANDOMIZED500_ZIP = "aloha-agilex_randomized_500.zip"
# zip members live under "<prefix>/<sub>/..."; keep only these subs.
_KEEP_SUBS = ("/video/", "/instructions/")


def _task_name(zip_path: str) -> str:
    """``.../dataset/<task>/aloha-agilex_*.zip`` -> ``<task>``."""
    return os.path.basename(os.path.dirname(zip_path))


def extract_task(zip_path: str, out_root: str, keep_subs=_KEEP_SUBS) -> int:
    """Extract video/ + instructions/ from one RoboTwin zip.

    Members ``<prefix>/video/episodeN.mp4`` are flattened to
    ``<out_root>/<task>/video/episodeN.mp4`` (the redundant variant prefix is
    dropped, so clean/randomized land in the same per-task layout). Idempotent:
    members already present on disk are skipped. Returns the number of files written.
    """
    task = _task_name(zip_path)
    written = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = "/" + info.filename
            if not any(sub in name for sub in keep_subs):
                continue
            # strip leading "aloha-agilex_clean_50/" so output is <task>/<sub>/...
            rel = info.filename.split("/", 1)[1] if "/" in info.filename else info.filename
            dst = os.path.join(out_root, task, rel)
            if os.path.exists(dst) and os.path.getsize(dst) == info.file_size:
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with zf.open(info) as src, open(dst, "wb") as out:
                out.write(src.read())
            written += 1
    return written


def extract_all(robotwin_root: str, out_root: str,
                tasks: Optional[List[str]] = None,
                zip_name: str = CLEAN50_ZIP) -> List[str]:
    """Extract video/ + instructions/ for every *zip_name* task under *robotwin_root*.

    *robotwin_root* is the dir containing the per-task subdirs (i.e. the
    ``dataset/`` directory). *zip_name* selects the variant (``CLEAN50_ZIP`` or
    ``RANDOMIZED500_ZIP``). Returns the sorted list of task names extracted.
    """
    pattern = os.path.join(robotwin_root, "*", zip_name)
    zips = sorted(glob.glob(pattern))
    if tasks is not None:
        zips = [z for z in zips if _task_name(z) in set(tasks)]
    if not zips:
        raise FileNotFoundError(f"no {zip_name} under {robotwin_root}")
    done = []
    for zp in zips:
        task = _task_name(zp)
        n = extract_task(zp, out_root)
        print(f"[extract] {task}: +{n} files")
        done.append(task)
    return done
