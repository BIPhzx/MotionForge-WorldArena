"""Multi-GPU generation harness for WorldArena.

A single plain Wan2.2-TI2V-5B i2v call per episode (121 frames, first-frame
conditioning, instruction as prompt). Reuses the FlowWAM accelerate harness and
output layout; the dual-stream / flow-codec / refiner pipeline is intentionally
replaced by one pipe(...) call.

Raw baseline:  --lora_path omitted.
LoRA:          --lora_path <ckpt>  (once build_pipeline wires LoRA loading).

Output layout (consumed by third_party/flowwam/generate_summary.py):
    {output_dir}/{model_name}_test/{episode_name}.mp4

Run (after `pip install -e .`):
    accelerate launch --num_processes=8 --num_machines=1 \
        --module motionforge.infer.generate \
        --test_dataset_dir <dir> --output_dir <out> --local_model_path <weights>
"""

import os
import argparse
import datetime

from torch.utils.data import DataLoader, Subset

from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs

from motionforge.data.dataset import RawFirstFrameDataset
from motionforge.models.pipeline import build_pipeline
from motionforge.utils.video import save_video


def parse_args():
    p = argparse.ArgumentParser(description="Wan2.2-TI2V-5B i2v generation.")
    p.add_argument("--test_dataset_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--model_name", type=str, default="RawWan")
    p.add_argument("--local_model_path", type=str, default=None,
                   help="Directory containing Wan2.2-TI2V-5B weights.")
    p.add_argument("--lora_path", type=str, default=None,
                   help="Optional trained LoRA checkpoint (raw baseline if omitted).")
    p.add_argument("--full_dit_ckpt", type=str, default=None,
                   help="Optional full-parameter fine-tune DiT checkpoint (the safetensors "
                        "from configs/train/stage1_full_ft.yaml). Mutually exclusive with --lora_path.")
    p.add_argument("--instruction_variant", type=int, default=0)
    p.add_argument("--num_output_frames", type=int, default=121)
    p.add_argument("--size", type=int, nargs=2, default=[640, 480],
                   help="Output resolution as: width height.")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--cfg_scale", type=float, default=5.0)
    p.add_argument("--sigma_shift", type=float, default=5.0)
    p.add_argument("--negative_prompt", type=str, default="")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--max_episodes", type=int, default=None)
    p.add_argument("--episodes", type=str, nargs="+", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    nccl_timeout = InitProcessGroupKwargs(timeout=datetime.timedelta(seconds=3600))
    accelerator = Accelerator(kwargs_handlers=[nccl_timeout])
    device = accelerator.device

    dir_suffix = (
        f"{args.model_name}_test"
        if args.instruction_variant == 0
        else f"{args.model_name}_test_{args.instruction_variant}"
    )
    video_out_dir = os.path.join(args.output_dir, dir_suffix)
    if accelerator.is_main_process:
        os.makedirs(video_out_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    size = tuple(args.size)
    dataset = RawFirstFrameDataset(
        test_dataset_dir=args.test_dataset_dir,
        size=size,
        instruction_variant=args.instruction_variant,
    )

    if args.episodes is not None:
        ep_set = set(args.episodes)
        dataset.samples = [s for s in dataset.samples if s["episode_name"] in ep_set]
        if accelerator.is_main_process:
            print(f"[Filter] Running only {len(dataset.samples)} episode(s)")
    elif args.max_episodes is not None and args.max_episodes < len(dataset.samples):
        dataset.samples = dataset.samples[:args.max_episodes]
        if accelerator.is_main_process:
            print(f"[QuickTest] Limiting to {args.max_episodes} episodes")

    rank_indices = list(
        range(accelerator.process_index, len(dataset), accelerator.num_processes)
    )
    dataset = Subset(dataset, rank_indices)
    dataloader = DataLoader(
        dataset, batch_size=1, shuffle=False,
        num_workers=args.num_workers, pin_memory=False,
        collate_fn=lambda x: x[0],
    )

    pipe = build_pipeline(device, args.local_model_path, lora_path=args.lora_path,
                          full_dit_ckpt=args.full_dit_ckpt)

    for batch in dataloader:
        episode_name = batch["episode_name"]
        prompt = batch["prompt"]
        reference_image = batch["reference_image"]

        print(
            f"[Rank {accelerator.process_index}] {episode_name}: prompt={prompt!r}",
            flush=True,
        )

        frames = pipe(
            prompt=prompt,
            negative_prompt=args.negative_prompt,
            input_image=reference_image,
            num_frames=args.num_output_frames,
            height=size[1],
            width=size[0],
            cfg_scale=args.cfg_scale,
            sigma_shift=args.sigma_shift,
            num_inference_steps=args.num_inference_steps,
            seed=args.seed,
            tiled=True,
        )

        out_path = os.path.join(video_out_dir, f"{episode_name}.mp4")
        save_video(frames, out_path, fps=args.fps)
        if len(frames) != args.num_output_frames:
            raise RuntimeError(
                f"{episode_name}: expected {args.num_output_frames} frames, "
                f"got {len(frames)}"
            )
        print(
            f"[Rank {accelerator.process_index}] {episode_name}: "
            f"{len(frames)}f -> {out_path}",
            flush=True,
        )

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        n_sub = len([f for f in os.listdir(video_out_dir) if f.endswith(".mp4")])
        print(f"[Done] {n_sub} videos -> {video_out_dir}")


if __name__ == "__main__":
    main()
