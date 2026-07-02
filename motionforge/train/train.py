"""Stage-1 LoRA training entry for Wan2.2-TI2V-5B on RoboTwin clean_50.

Drives the vendored DiffSynth model/checkpoint machinery (``WanTrainingModule`` +
``ModelLogger``) but runs **our own training loop** so the log is readable: one
clean line per step with epoch / step / loss / lr / throughput, and the
pipeline's nested progress bars (VAE encode, …) are silenced.

Config model (so experiments stay easy to tweak and extend):
    a YAML (``--config``) supplies the defaults — the single source of truth for
    an experiment — and any CLI flag overrides the YAML. A new experiment is just
    a new YAML. See configs/train/stage1_lora.yaml.

    accelerate launch -m motionforge.train.train --config configs/train/stage1_lora.yaml
    accelerate launch -m motionforge.train.train --config configs/train/stage1_lora.yaml --lora_rank 24
"""

import argparse
import os
import re
import time
from typing import Any

import yaml
import torch

import motionforge  # noqa: F401 — vendored diffsynth on sys.path
from diffsynth.trainers.utils import wan_parser

from motionforge.data.dataset import build_train_dataset
from motionforge.train.checkpoint import FullStateModelLogger
from motionforge.train.wan_lora_module import WanTrainingModule


def _silence_nested_tqdm():
    """Force-disable every tqdm progress bar in this process.

    The pipeline creates bars deep inside ``model(data)`` (e.g. VAE encode passes
    ``disable=False`` explicitly, so a soft default won't suppress it) and they
    spam the log with carriage returns. We provide our own per-step logging, so
    no tqdm bar is wanted here — override ``disable`` outright.
    """
    import tqdm as _t

    _orig_init = _t.std.tqdm.__init__

    def _init(self, *args, **kwargs):
        kwargs["disable"] = True
        _orig_init(self, *args, **kwargs)

    _t.std.tqdm.__init__ = _init


def build_parser():
    parser = wan_parser()
    parser.add_argument(
        "--config", type=str, default=None,
        help="YAML of training args (defaults); any CLI flag overrides it.",
    )
    # wan_parser has --use_gradient_checkpointing_offload but not these.
    parser.add_argument(
        "--local_model_path", type=str, default="models",
        help="Dir with the Wan2.2-TI2V-5B weights (root or the model dir).",
    )
    parser.add_argument(
        "--use_gradient_checkpointing", action="store_true", default=False,
        help="Activation checkpointing in the DiT (memory for compute).",
    )
    parser.add_argument(
        "--log_interval", type=int, default=1,
        help="Print a training line every N optimizer steps.",
    )
    parser.add_argument(
        "--resume_checkpoint", type=str, default=None,
        help="Full DiT checkpoint to load before training, e.g. ckpt/.../step-17000.safetensors.",
    )
    parser.add_argument(
        "--resume_step", type=int, default=None,
        help="Logical global step for resumed training. Defaults to parsing step-N from --resume_checkpoint.",
    )
    parser.add_argument(
        "--freeze_dit_except", type=str, default=None,
        help="Partial full-FT: comma-separated name substrings; only DiT params whose "
             "name contains one stay trainable, the rest are frozen (e.g. 'cross_attn'). "
             "Applies on top of trainable_models=dit. Empty/None = train whole DiT.",
    )
    return parser


def _apply_yaml_defaults(parser, config_path):
    """Make the YAML the source of defaults; CLI still overrides via argparse.

    Unknown keys are warned about (typo guard / forward-declared knobs), and any
    key the YAML provides has its ``required`` flag cleared so the YAML alone is
    sufficient to launch.
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f) or {}
    known = {a.dest for a in parser._actions}
    unknown = sorted(k for k in cfg if k not in known)
    if unknown:
        print(f"[train] WARNING: ignoring unknown config keys in {config_path}: {unknown}")
    applied = {k: v for k, v in cfg.items() if k in known}
    parser.set_defaults(**applied)
    for action in parser._actions:
        if action.dest in applied:
            action.required = False
    return applied


def _infer_resume_step(resume_checkpoint):
    if not resume_checkpoint:
        return 0
    match = re.search(r"(?:^|[/-])step-(\d+)\.safetensors$", resume_checkpoint)
    if match:
        return int(match.group(1))
    return 0


def _train_loop(args, dataset, model, model_logger):
    """Our AdamW + accelerate loop — mirrors DiffSynth's launch_training_task but
    logs loss/lr/throughput and reuses ModelLogger for checkpointing."""
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs

    optimizer = torch.optim.AdamW(
        model.trainable_modules(), lr=args.learning_rate, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    loader_kwargs: dict[str, Any] = dict(
        shuffle=True, batch_size=args.batch_size,
        collate_fn=lambda x: x[0], num_workers=args.dataset_num_workers,
    )
    if args.dataset_num_workers > 0:
        # Keep workers alive across epochs and prefetch ahead so video decoding
        # never starves the GPU between steps.
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4
    dataloader = torch.utils.data.DataLoader(dataset, **loader_kwargs)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )
    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)

    steps_per_epoch = len(dataloader)
    total_steps = steps_per_epoch * args.num_epochs
    resume_step = int(args.resume_step or 0)
    if resume_step > total_steps:
        raise ValueError(f"resume_step={resume_step} exceeds total_steps={total_steps}")
    model_logger.num_steps = resume_step
    eff_batch = accelerator.num_processes * args.batch_size * args.gradient_accumulation_steps
    if accelerator.is_main_process:
        print(
            f"[train] start | epochs={args.num_epochs} steps/epoch={steps_per_epoch} "
            f"total={total_steps} | gpus={accelerator.num_processes} "
            f"grad_accum={args.gradient_accumulation_steps} eff_batch={eff_batch} | "
            f"lr={args.learning_rate} lora_rank={args.lora_rank} "
            f"grad_ckpt={args.use_gradient_checkpointing} save_steps={args.save_steps} "
            f"resume_step={resume_step}",
            flush=True,
        )

    global_step, ema, t_prev = resume_step, None, time.time()
    while global_step < total_steps:
        for data in dataloader:
            if global_step >= total_steps:
                break
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                loss = model({}, inputs=data) if dataset.load_from_cache else model(data)
                accelerator.backward(loss)
                optimizer.step()
                model_logger.on_step_end(accelerator, model, args.save_steps)
                scheduler.step()
            global_step += 1

            if accelerator.is_main_process and global_step % args.log_interval == 0:
                epoch_id = (global_step - 1) // steps_per_epoch
                step_in_epoch = (global_step - 1) % steps_per_epoch + 1
                loss_v = loss.detach().item()
                ema = loss_v if ema is None else 0.9 * ema + 0.1 * loss_v
                now = time.time()
                its = args.log_interval / max(now - t_prev, 1e-6)
                t_prev = now
                print(
                    f"[train] e{epoch_id + 1}/{args.num_epochs} "
                    f"s{step_in_epoch}/{steps_per_epoch} (gs{global_step}/{total_steps}) | "
                    f"loss {loss_v:.4f} ema {ema:.4f} | lr {scheduler.get_last_lr()[0]:.2e} | "
                    f"{its:.2f} it/s",
                    flush=True,
                )
        if args.save_steps is None:
            epoch_id = (global_step - 1) // steps_per_epoch if global_step else 0
            model_logger.on_epoch_end(accelerator, model, epoch_id)
    model_logger.on_training_end(accelerator, model, args.save_steps)
    if accelerator.is_main_process:
        print(f"[train] done | {global_step} steps | checkpoints in {args.output_path}", flush=True)


def main():
    _silence_nested_tqdm()

    # Two-phase parse: read --config first (ignoring required args), fold the
    # YAML into the parser as defaults, then parse for real.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    pre_args, _ = pre.parse_known_args()

    parser = build_parser()
    if pre_args.config:
        _apply_yaml_defaults(parser, pre_args.config)
    args = parser.parse_args()
    if args.resume_step is None:
        args.resume_step = _infer_resume_step(args.resume_checkpoint)

    dataset = build_train_dataset(
        args.dataset_metadata_path,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        repeat=args.dataset_repeat,
        base_path=args.dataset_base_path,
        data_file_keys=tuple(args.data_file_keys.split(",")),
    )

    model = WanTrainingModule(
        local_model_path=args.local_model_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        resume_checkpoint=args.resume_checkpoint,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        freeze_dit_except=args.freeze_dit_except,
    )

    # FullStateModelLogger == ModelLogger for LoRA/DDP/ZeRO-2, but its save also
    # works under ZeRO-3 (gathers the sharded DiT on all ranks) — needed for
    # full-parameter FT. See motionforge/train/checkpoint.py.
    # Full/partial DiT fine-tune → save the whole DiT (so partial-freeze ckpts
    # are loadable, not just the trainable subset). Plain LoRA → trainable-only.
    _dit_ft = bool(args.trainable_models) and "dit" in args.trainable_models.split(",")
    model_logger = FullStateModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt or "pipe.dit.",
        full_dit_state=_dit_ft,
    )
    _train_loop(args, dataset, model, model_logger)


if __name__ == "__main__":
    main()
