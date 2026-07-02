"""Training metadata (DiffSynth CSV) and the local GT-val split.

DiffSynth training is driven by a CSV with columns image,video,prompt
(--data_file_keys "image,video", --extra_inputs input_image for TI2V-5B).

Local GT-val (v2 §5.0): test_dataset has no GT, so split the public 50
episodes/task by index into 35 train / 5 val / 10 held local-test → 1750 train,
250 GT-val, 500 local-test mirror. Stage metadata is the concatenation of A
(RoboTwin) + anchor + small B.
"""

import csv
import json
from typing import List, Dict

# `instr` points at the episode's instruction JSON; the training dataset samples
# a random "seen" phrasing from it per item (paraphrase augmentation). `prompt`
# stays = seen[0] as a stable fallback when paraphrase_aug is off.
CSV_FIELDS = ["image", "video", "prompt", "instr"]


def write_metadata_csv(rows: List[Dict], csv_path: str) -> None:
    """Write rows with keys {image, video, prompt} to a DiffSynth metadata CSV."""
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in CSV_FIELDS})


def assign_split(ep_idx: int, n_train: int = 35, n_val: int = 5) -> str:
    """Map an episode index to a split (v2 §5.0, deterministic per task).

    Default: 0..n_train-1 -> 'train', next n_val -> 'val', remainder -> 'test'.
    With the public 50/task and defaults (35, 5) this yields 35/5/10 per task.
    """
    if ep_idx < n_train:
        return "train"
    if ep_idx < n_train + n_val:
        return "val"
    return "test"


def split_gt_val(episodes: List[Dict], out_path: str,
                 n_train: int = 35, n_val: int = 5) -> Dict[str, List[str]]:
    """Assign each episode a split by per-task index and write ``split.json``.

    *episodes* is a list of dicts each carrying ``key`` (e.g. ``task/episodeN``)
    and ``ep_idx``. Returns {'train': [...], 'val': [...], 'test': [...]} of keys.
    """
    split: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    for ep in episodes:
        split[assign_split(ep["ep_idx"], n_train, n_val)].append(ep["key"])
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)
    return split


def concat_stage_metadata(csv_paths: List[str], out_csv: str) -> None:
    """Concatenate per-source metadata CSVs (A + anchor + B) into one stage CSV."""
    rows: List[Dict] = []
    for p in csv_paths:
        with open(p, newline="", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    write_metadata_csv(rows, out_csv)
