"""Stage-2 batch refiner: SeedVR2-3B super-resolution over a dir of mp4s.

Decoupled from Stage-1: reads finished 640x480 generations (e.g.
outputs/eval/test_step10000/step-10000_test/) and writes super-resolved mp4s
(~816x1104) in the same {model_name}_test/ layout so
third_party/flowwam/generate_summary.py can pack them unchanged.

Runs in the dedicated `seedvr` conda env (torch 2.3 + flash_attn), NOT
motionforge. Multi-GPU via accelerate; each rank refines a disjoint shard of
episodes (sp_size=1 makes SeedVR's sync_data a no-op, so ranks are independent).
Resumable: existing outputs are skipped unless --overwrite.

Run (see scripts/infer/run_refine.sh):
    accelerate launch --num_processes=8 --num_machines=1 \
        scripts/infer/refine_seedvr.py \
        --input_dir  outputs/eval/test_step10000/step-10000_test \
        --output_dir outputs/eval/test_step10000_sr \
        --model_name step-10000_sr [--max_episodes 50]
"""

import os
import sys
import glob
import argparse

import numpy as np
import cv2
import imageio

# Make `import motionforge` resolve without pip-install in the seedvr env.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
import datetime

from motionforge.refiner.runtime import load_runner, refine_clip
from motionforge.refiner.temporal_blend import blend_arrays


def parse_args():
    p = argparse.ArgumentParser(description="SeedVR2-3B Stage-2 batch refiner.")
    p.add_argument("--input_dir", type=str, required=True,
                   help="Dir of Stage-1 mp4s (episode*.mp4).")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--model_name", type=str, default="refined",
                   help="Output videos go to {output_dir}/{model_name}_test/.")
    p.add_argument("--refiner_ckpt_dir", type=str, default=None,
                   help="Dir with seedvr2_ema_3b.pth + ema_vae.pth "
                        "(default models/seedvr2_3b/).")
    p.add_argument("--alpha", type=float, default=0.7,
                   help="Blend: alpha*refined + (1-alpha)*original.")
    p.add_argument("--res_h", type=int, default=720)
    p.add_argument("--res_w", type=int, default=1280)
    p.add_argument("--sample_steps", type=int, default=1)
    p.add_argument("--seed", type=int, default=666)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--episodes", type=str, nargs="+", default=None)
    p.add_argument("--max_episodes", type=int, default=None)
    p.add_argument("--overwrite", action="store_true",
                   help="Re-refine episodes whose output already exists.")
    return p.parse_args()


def read_rgb_frames(mp4_path):
    """Read all frames of an mp4 as a (T, H, W, 3) uint8 RGB ndarray."""
    cap = cv2.VideoCapture(mp4_path)
    frames = []
    while cap.isOpened():
        ret, bgr = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {mp4_path}")
    return np.stack(frames, axis=0)


def main():
    args = parse_args()
    nccl_timeout = InitProcessGroupKwargs(timeout=datetime.timedelta(seconds=3600))
    accelerator = Accelerator(kwargs_handlers=[nccl_timeout])

    video_out_dir = os.path.join(args.output_dir, f"{args.model_name}_test")
    if accelerator.is_main_process:
        os.makedirs(video_out_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    # Discover episodes (sorted, deterministic across ranks).
    all_mp4 = sorted(glob.glob(os.path.join(args.input_dir, "episode*.mp4")))
    episodes = [os.path.splitext(os.path.basename(p))[0] for p in all_mp4]
    if args.episodes is not None:
        keep = set(args.episodes)
        episodes = [e for e in episodes if e in keep]
    elif args.max_episodes is not None:
        episodes = episodes[:args.max_episodes]

    if accelerator.is_main_process:
        print(f"[Refine] {len(episodes)} episodes from {args.input_dir} "
              f"-> {video_out_dir} (alpha={args.alpha}, res={args.res_h}x{args.res_w}, "
              f"steps={args.sample_steps})", flush=True)

    refiner = load_runner(
        ckpt_dir=args.refiner_ckpt_dir,
        sp_size=1,
        sample_steps=args.sample_steps,
        seed=args.seed,
    )

    # Disjoint shard per rank (sp_size=1 -> sync_data no-op -> ranks independent).
    rank_eps = episodes[accelerator.process_index::accelerator.num_processes]

    for ep in rank_eps:
        out_path = os.path.join(video_out_dir, f"{ep}.mp4")
        if os.path.exists(out_path) and not args.overwrite:
            print(f"[Rank {accelerator.process_index}] {ep}: skip (exists)", flush=True)
            continue

        in_path = os.path.join(args.input_dir, f"{ep}.mp4")
        original = read_rgb_frames(in_path)  # (T,H,W,3) uint8 RGB

        try:
            refined = refine_clip(refiner, original,
                                  res_h=args.res_h, res_w=args.res_w)
            out_np = blend_arrays(refined, original, alpha=args.alpha)
            tag = f"{out_np.shape[0]}f {out_np.shape[2]}x{out_np.shape[1]}"
        except Exception as e:  # noqa: BLE001 — keep batch alive
            out_np = original
            tag = f"FALLBACK stage1 ({type(e).__name__}: {e})"

        imageio.mimwrite(out_path, list(out_np), fps=args.fps)
        print(f"[Rank {accelerator.process_index}] {ep}: {tag} -> {out_path}",
              flush=True)

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        n = len([f for f in os.listdir(video_out_dir) if f.endswith(".mp4")])
        print(f"[Done] {n} videos -> {video_out_dir}")


if __name__ == "__main__":
    main()
