"""Merge a trained LoRA into the base DiT → full DiT safetensors.

So full-FT can `--resume_checkpoint` from the LoRA's (good-physics) weights and
test whether full-parameter training degrades an already-good model (Stage 2B/B3).

build_pipeline already fuses the LoRA in-place: diffsynth's LoRAFromCivitai.load
does `state_dict_model[name] += lora_weight; model.load_state_dict(...)`
(third_party/diffsynth/models/lora.py:83-87). We just snapshot pipe.dit.state_dict()
(bare keys, matching the full-FT `remove_prefix_in_ckpt: pipe.dit.` convention).

Usage:
    CUDA_VISIBLE_DEVICES=<free_gpu> \
      python scripts/infer/merge_lora_to_dit.py <lora_ckpt> <out.safetensors>
"""
import os
import sys

import torch
from safetensors.torch import save_file

from motionforge.models.pipeline import build_pipeline

lora_ckpt = sys.argv[1]
out_path = sys.argv[2]

# build_pipeline(device, local_model_path, lora_path=...) loads base + fuses LoRA.
# The inference pipeline wraps some layers (norm_q/norm_k/patch_embedding), so its
# state_dict keys carry an extra ".module." — strip it so keys match the clean DiT
# (== the full-FT checkpoints, loadable via build_pipeline(full_dit_ckpt=...)).
pipe = build_pipeline("cuda", "models", lora_path=lora_ckpt)
sd = {k.replace(".module.", "."): v.detach().to("cpu", torch.bfloat16).contiguous()
      for k, v in pipe.dit.state_dict().items()}
os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
save_file(sd, out_path)
print(f"[merge] fused {lora_ckpt} -> {out_path} ({len(sd)} tensors)", flush=True)
