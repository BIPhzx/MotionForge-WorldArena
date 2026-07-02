"""Stage-1 LoRA training module for Wan2.2-TI2V-5B (text/image → video).

A thin ``DiffusionTrainingModule`` that *drives* the vendored DiffSynth machinery
instead of reimplementing the model forward (CLAUDE.md: reuse, never write Wan API
from memory):

  - ``__init__``  : build the bare pipe (motionforge.models.pipeline) → LoRA inject
                    + freeze base via ``switch_pipe_to_training_mode``.
  - ``forward_preprocess`` : assemble the same ``inputs_shared`` dict the inference
                    ``WanVideoPipeline.__call__`` builds, then run ``pipe.units``
                    (NoiseInitializer→noise, InputVideoEmbedder→input_latents,
                    PromptEmbedder→context, ImageEmbedderFused→first-frame latent
                    for TI2V-5B). Units self-gate on DiT flags / None inputs.
  - ``forward``   : delegate to ``pipe.training_loss`` (flow-matching MSE).

This is the plain-LoRA analogue of upstream FlowWAM training/world_model_module.py
(which adds the dual-stream/flow extras we don't use).
"""

import os

import torch

import motionforge  # noqa: F401 — vendored diffsynth on sys.path
from diffsynth.models.utils import load_state_dict
from diffsynth.trainers.utils import DiffusionTrainingModule

from motionforge.models.pipeline import build_training_pipeline

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class WanTrainingModule(DiffusionTrainingModule):
    """Wan2.2-TI2V-5B LoRA trainer driving the stock pipeline units + loss."""

    def __init__(
        self,
        local_model_path=None,
        trainable_models=None,
        lora_base_model="dit",
        lora_target_modules="q,k,v,o,ffn.0,ffn.2",
        lora_rank=16,
        lora_checkpoint=None,
        resume_checkpoint=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        freeze_dit_except=None,
    ):
        super().__init__()
        # Build on CPU; accelerate.prepare() places params on each rank's GPU.
        self.pipe = build_training_pipeline(local_model_path, device="cpu")

        if resume_checkpoint is not None:
            self._load_resume_checkpoint(resume_checkpoint)

        # Freeze the base, inject LoRA, set scheduler to training mode. With
        # trainable_models=None this freezes everything except the injected LoRA.
        self.switch_pipe_to_training_mode(
            self.pipe,
            trainable_models,
            lora_base_model,
            lora_target_modules,
            lora_rank,
            lora_checkpoint=lora_checkpoint,
            enable_fp8_training=False,
        )

        # Partial full-FT: keep only DiT params whose name contains one of the
        # given substrings trainable; freeze the rest. Preserves base priors
        # (e.g. self_attn = scene/physics dynamics) while adapting a subset
        # (e.g. cross_attn = text/instruction grounding). Optimizer picks up the
        # survivors via trainable_modules()=filter(requires_grad).
        if freeze_dit_except:
            keep = [s for s in freeze_dit_except.split(",") if s]
            n_train = n_total = 0
            for name, p in self.pipe.dit.named_parameters():
                n_total += 1
                trainable = any(s in name for s in keep)
                p.requires_grad_(trainable)
                n_train += int(trainable)
            print(
                f"[freeze_dit_except={keep}] DiT partial-FT: "
                f"{n_train}/{n_total} param tensors trainable",
                flush=True,
            )

        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs else []
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary

    def _load_resume_checkpoint(self, ckpt_path):
        print(f"[resume] loading full-FT DiT checkpoint: {ckpt_path}", flush=True)
        state_dict = load_state_dict(ckpt_path, torch_dtype=self.pipe.torch_dtype, device="cpu")
        missing, unexpected = self.pipe.dit.load_state_dict(state_dict, strict=False)
        n_buffers = sum(1 for _ in self.pipe.dit.buffers())
        if unexpected:
            raise RuntimeError(f"resume checkpoint has unexpected keys: {unexpected[:8]}...")
        if len(missing) > n_buffers:
            raise RuntimeError(
                f"resume checkpoint is missing {len(missing)} keys (> {n_buffers} buffers); "
                f"first few: {missing[:8]}"
            )
        print(
            f"[resume] loaded {len(state_dict)} DiT tensors "
            f"({len(missing)} buffers kept from base)",
            flush=True,
        )

    def _sync_pipe_device(self):
        """Point pipe.device at wherever accelerate actually placed the params.

        BasePipeline doesn't override .to(), so pipe.device would otherwise stay
        the construction-time "cpu". Reading it from a DiT param works for single-
        and multi-GPU (each rank's params live on its own device).
        """
        self.pipe.device = next(self.pipe.dit.parameters()).device

    def forward_preprocess(self, data):
        self._sync_pipe_device()
        first = data["video"][0]
        width, height = first.size  # PIL (W, H)
        input_image = None
        if data.get("image"):
            input_image = data["image"][0]

        # Mirror WanVideoPipeline.__call__ inputs_shared (wan_video_new.py:515),
        # overriding the training-relevant fields; unset keys default to None so
        # the optional/take-over units no-op. cfg_scale=1 skips the negative path.
        inputs_shared = {
            "input_image": input_image,
            "end_image": None,
            "input_video": data["video"],
            "denoising_strength": 1.0,
            "control_video": None,
            "reference_image": None,
            "camera_control_direction": None,
            "camera_control_speed": None,
            "camera_control_origin": None,
            "vace_video": None, "vace_video_mask": None,
            "vace_reference_image": None, "vace_scale": 1.0,
            "seed": None, "rand_device": "cpu",
            "height": height, "width": width, "num_frames": len(data["video"]),
            "cfg_scale": 1.0, "cfg_merge": False, "sigma_shift": 5.0,
            "motion_bucket_id": None, "longcat_video": None,
            "tiled": True, "tile_size": (30, 52), "tile_stride": (15, 26),
            "sliding_window_size": None, "sliding_window_stride": None,
            "input_audio": None, "audio_sample_rate": None, "s2v_pose_video": None,
            "audio_embeds": None, "s2v_pose_latents": None, "motion_video": None,
            "animate_pose_video": None, "animate_face_video": None,
            "animate_inpaint_video": None, "animate_mask_video": None,
            "vap_video": None,
            # consumed downstream by training_loss / model_fn
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }
        inputs_posi = {"prompt": data["prompt"], "positive": True}
        inputs_nega = {"negative_prompt": "", "positive": False}

        for unit in self.pipe.units:
            inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(
                unit, self.pipe, inputs_shared, inputs_posi, inputs_nega
            )
        return {**inputs_shared, **inputs_posi}

    def forward(self, data, inputs=None, return_inputs=False):
        if inputs is None:
            inputs = self.forward_preprocess(data)
        if return_inputs:
            return inputs
        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}
        return self.pipe.training_loss(**models, **inputs)
