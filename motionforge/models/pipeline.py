"""Wan2.2-TI2V-5B pipeline construction — the ONLY place that touches the
DiffSynth/Wan API. All inference (raw baseline + LoRA) goes through here.

The ``model_configs`` mirror upstream FlowWAM inference/world_model_inference.py:build_pipeline
so the exact same base weights are loaded.
"""

import glob
import os

import motionforge  # noqa: F401  -- ensures vendored diffsynth is on sys.path
import torch

from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig


def _resolve_wan_model_dir(local_model_path):
    """Return the concrete Wan2.2-TI2V-5B directory from a root or model dir."""
    if local_model_path is None:
        local_model_path = os.path.join(motionforge.REPO_ROOT, "models")

    candidates = [
        local_model_path,
        os.path.join(local_model_path, "Wan-AI", "Wan2.2-TI2V-5B"),
        os.path.join(local_model_path, "Wan2.2-TI2V-5B"),
    ]
    for path in candidates:
        if os.path.exists(os.path.join(path, "Wan2.2_VAE.pth")):
            return os.path.abspath(path)

    raise FileNotFoundError(
        "Wan2.2-TI2V-5B weights not found. Pass --local_model_path as either "
        "the models root or the concrete Wan2.2-TI2V-5B directory."
    )


def _one_file(model_dir, pattern):
    matches = sorted(glob.glob(os.path.join(model_dir, pattern)))
    if not matches:
        raise FileNotFoundError(f"Missing model file pattern: {model_dir}/{pattern}")
    if len(matches) != 1:
        raise RuntimeError(f"Expected one file for {pattern}, found {len(matches)}")
    return matches[0]


def _from_pretrained(model_dir, device):
    """``WanVideoPipeline.from_pretrained`` with the local TI2V-5B weights.

    Single source of the model_configs (T5 + DiT shards + Wan2.2 VAE + umt5-xxl
    tokenizer) shared by inference and training, so the exact same base loads.
    """
    diffusion_files = sorted(
        glob.glob(os.path.join(model_dir, "diffusion_pytorch_model*.safetensors"))
    )
    if not diffusion_files:
        raise FileNotFoundError(
            f"Missing diffusion_pytorch_model*.safetensors under {model_dir}"
        )
    return WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=str(device),
        model_configs=[
            ModelConfig(path=_one_file(model_dir, "models_t5_umt5-xxl-enc-bf16.pth"),
                        offload_device="cpu"),
            ModelConfig(path=diffusion_files, offload_device="cpu"),
            ModelConfig(path=_one_file(model_dir, "Wan2.2_VAE.pth"),
                        offload_device="cpu"),
        ],
        tokenizer_config=ModelConfig(path=os.path.join(model_dir, "google", "umt5-xxl")),
        redirect_common_files=False,
    )


def build_training_pipeline(local_model_path=None, device="cpu"):
    """Bare Wan2.2-TI2V-5B pipeline for LoRA training.

    Built on CPU with **no** vram-management and **no** LoRA: the trainer
    (``DiffusionTrainingModule.switch_pipe_to_training_mode``) injects LoRA and
    freezes the base, and accelerate moves the module to the GPU. Training relies
    on gradient checkpointing rather than vram-management for memory.
    """
    model_dir = _resolve_wan_model_dir(local_model_path)
    return _from_pretrained(model_dir, device)


def build_pipeline(device, local_model_path, lora_path=None, full_dit_ckpt=None):
    """Build a Wan2.2-TI2V-5B pipeline.

    Parameters
    ----------
    device : torch.device
    local_model_path : str
        Directory containing the Wan2.2-TI2V-5B weights.
    lora_path : str or None
        If given, load a trained LoRA on top of the base DiT. ``None`` →
        raw zero-shot baseline (no adaptation).
    full_dit_ckpt : str or None
        If given, overwrite the DiT weights with a full-parameter fine-tune
        checkpoint (the safetensors written by ``configs/train/stage1_full_ft.yaml``
        — prefix-stripped, so its keys match ``pipe.dit``). Mutually exclusive
        with ``lora_path``.

    Returns
    -------
    WanVideoPipeline
    """
    if lora_path is not None and full_dit_ckpt is not None:
        raise ValueError("pass at most one of lora_path / full_dit_ckpt")
    model_dir = _resolve_wan_model_dir(local_model_path)
    pipe = _from_pretrained(model_dir, device)

    if full_dit_ckpt is not None:
        # Full-FT ckpt = the trained DiT params (no buffers — those came from the
        # base load above). strict=False tolerates the missing buffers; assert no
        # param is missing/unexpected so a key-format regression can't pass silently.
        from safetensors.torch import load_file

        state_dict = load_file(full_dit_ckpt)
        missing, unexpected = pipe.dit.load_state_dict(state_dict, strict=False)
        n_buffers = sum(1 for _ in pipe.dit.buffers())
        if unexpected:
            raise RuntimeError(f"full_dit_ckpt has unexpected keys: {unexpected[:8]}...")
        if len(missing) > n_buffers:
            raise RuntimeError(
                f"full_dit_ckpt is missing {len(missing)} keys (> {n_buffers} buffers); "
                f"first few: {missing[:8]}"
            )
        print(f"[pipeline] loaded full-FT DiT {full_dit_ckpt} "
              f"({len(state_dict)} tensors; {len(missing)} buffers kept from base)")

    if lora_path is not None:
        # Merge the trained LoRA into the DiT weights via the vendored loader
        # (diffsynth/lora/GeneralLoRALoader, driven by WanVideoPipeline.load_lora).
        # alpha=1.0 because training used lora_alpha=lora_rank (peft scale α/r=1),
        # and our ckpts strip the "pipe.dit." prefix → keys are
        # blocks.N.<attn>.<proj>.lora_{A,B}.default.weight, which the loader maps
        # onto the matching DiT submodules. Merge before enabling vram management.
        pipe.load_lora(pipe.dit, lora_config=lora_path, alpha=1)

    if (device.type if hasattr(device, "type") else str(device)).startswith("cuda"):
        pipe.enable_vram_management()
  
    return pipe
