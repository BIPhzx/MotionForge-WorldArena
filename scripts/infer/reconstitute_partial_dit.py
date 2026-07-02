"""Reconstitute a full DiT from a partial-freeze checkpoint.

`FullStateModelLogger.export_trainable_state_dict` saves only the *trainable*
params, so a `--freeze_dit_except` run writes an incomplete DiT (missing the
frozen tensors) that can't be loaded for inference. The frozen params are just
the base Wan2.2-TI2V-5B values (never updated during training), so the full DiT =
base DiT with the trained subset overlaid.

Usage (CPU only):
    python scripts/infer/reconstitute_partial_dit.py <partial.safetensors> <out.safetensors>
"""
import os
import sys

import torch
from safetensors.torch import load_file, save_file

from motionforge.models.pipeline import build_training_pipeline

partial_path = sys.argv[1]
out_path = sys.argv[2]

pipe = build_training_pipeline("models", device="cpu")   # base DiT (frozen values)
full = {k: v for k, v in pipe.dit.state_dict().items()}   # bare keys, 825 tensors
part = load_file(partial_path)                            # trained subset (bare keys)
missing = [k for k in part if k not in full]
if missing:
    raise SystemExit(f"partial ckpt has {len(missing)} keys not in base DiT: {missing[:5]}")
full.update(part)                                         # overlay trained params
full = {k: v.to(torch.bfloat16).contiguous() for k, v in full.items()}
os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
save_file(full, out_path)
print(f"[reconstitute] base+{len(part)} trained -> {out_path} ({len(full)} tensors)", flush=True)
