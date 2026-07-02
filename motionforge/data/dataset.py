"""Inference datasets.

``RawFirstFrameDataset`` is the minimal first-frame + instruction loader used by
the raw baseline and LoRA inference. It reuses FlowWAM's directory convention
(upstream FlowWAM inference/dataset_world_robotwin.py:_discover_episodes) but only requires the
first-frame PNG — the WorldArena test set ships first_frame + instruction only
(no action HDF5), so requiring the HDF5 would drop every episode.

``RoboTwinVideoDataset`` + the ``build_train_*`` factories are the stage-1 LoRA
training loader. They reuse the vendored DiffSynth ``VideoDataset`` (CSV parsing,
crop/resize, the DataLoader collate) and override *only* frame sampling: clip
lengths span 75-895 frames, so DiffSynth's first-N truncation would drop the tail
of 84% of episodes; we uniformly resample the full arc to a fixed num_frames,
matching the inference dataset's ``_uniform_resample_indices``.
"""

import os
import glob
import json
import random
from typing import List

import imageio
from PIL import Image
from torch.utils.data import Dataset, DataLoader

import motionforge  # noqa: F401  — puts the vendored diffsynth on sys.path
from diffsynth.trainers.utils import VideoDataset

from motionforge.utils.paths import DATA_DIR


class RawFirstFrameDataset(Dataset):
    """Yields {episode_name, prompt, reference_image} per test episode.

    Parameters
    ----------
    test_dataset_dir : str
        WorldArena ``test_dataset/`` root.
    size : (width, height)
        Output resolution; the first frame is resized to this.
    instruction_variant : int
        0 = ``instructions/`` (single-instruction submission). >0 reads
        ``instructions_{v}/`` (kept for completeness; Action Following is removed).
    """

    def __init__(self, test_dataset_dir, size=(640, 480), instruction_variant=0):
        self.test_dataset_dir = test_dataset_dir
        self.size = size  # (width, height)
        self.instruction_variant = instruction_variant
        self.samples = self._discover_episodes()
        instr_label = (
            "instructions" if instruction_variant == 0
            else f"instructions_{instruction_variant}"
        )
        print(
            f"[RawFirstFrame] {len(self.samples)} episodes, size={size}, "
            f"instructions={instr_label}"
        )

    def _discover_episodes(self):
        first_frame_dir = os.path.join(
            self.test_dataset_dir, "first_frame", "fixed_scene_task"
        )
        instr_subdir = (
            "instructions" if self.instruction_variant == 0
            else f"instructions_{self.instruction_variant}"
        )
        instr_dir = os.path.join(
            self.test_dataset_dir, instr_subdir, "fixed_scene_task"
        )

        samples = []
        for png_path in sorted(
            glob.glob(os.path.join(first_frame_dir, "episode*.png"))
        ):
            ep_name = os.path.splitext(os.path.basename(png_path))[0]
            samples.append({
                "episode_name": ep_name,
                "first_frame_path": png_path,
                "instruction_path": os.path.join(instr_dir, f"{ep_name}.json"),
            })
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        w, h = self.size
        first_frame = Image.open(sample["first_frame_path"]).convert("RGB")
        first_frame = first_frame.resize((w, h), Image.Resampling.BICUBIC)

        prompt = ""
        if os.path.exists(sample["instruction_path"]):
            with open(sample["instruction_path"], "r", encoding="utf-8") as f:
                data = json.load(f)
            prompt = data.get("instruction", "")

        return {
            "episode_name": sample["episode_name"],
            "prompt": prompt,
            "reference_image": first_frame,
        }


def _uniform_resample_indices(total: int, num_frames: int) -> List[int]:
    """Map [0, num_frames-1] -> [0, total-1] uniformly (full-arc coverage).

    Mirrors FlowWAM's inference convention
    (upstream FlowWAM inference/dataset_world_robotwin.py:_uniform_resample_indices).
    """
    if total <= 1:
        return [0] * num_frames
    return [round(i * (total - 1) / (num_frames - 1)) for i in range(num_frames)]


class RoboTwinVideoDataset(VideoDataset):
    """DiffSynth ``VideoDataset`` for RoboTwin, with two RoboTwin-specific tweaks.

    1. ``load_video`` resamples the *whole* clip to num_frames (instead of the
       parent's first-N truncation, which drops the tail of long episodes).
    2. **Instruction paraphrase augmentation**: each RoboTwin episode ships ~100
       "seen" instruction phrasings; training on only one barely teaches language
       grounding (hurts Instruction Following / Semantic Alignment). When an
       ``instr`` column (path to the episode's instruction JSON) is present and
       ``paraphrase_aug`` is on, each ``__getitem__`` samples a random *seen*
       phrasing as the prompt. ("unseen" is the eval distribution — never used.)

    Everything else (CSV/JSON parsing, crop/resize, the temporal-divisibility
    rule) is reused from the parent.
    """

    def __init__(self, *args, paraphrase_aug=True, instr_key="instr", **kwargs):
        super().__init__(*args, **kwargs)
        # launch_training_task (diffsynth.trainers.utils:561) reads this; the
        # parent VideoDataset doesn't define it. We don't use latent caching.
        self.load_from_cache = False
        self.paraphrase_aug = paraphrase_aug
        self.instr_key = instr_key
        self._seen_cache = {}  # instr rel-path -> list[str] of "seen" phrasings

    def _seen_instructions(self, rel_path):
        if rel_path not in self._seen_cache:
            try:
                with open(os.path.join(self.base_path, rel_path), encoding="utf-8") as f: # type: ignore
                    self._seen_cache[rel_path] = json.load(f).get("seen") or []
            except (OSError, json.JSONDecodeError):
                self._seen_cache[rel_path] = []
        return self._seen_cache[rel_path]

    def __getitem__(self, idx):
        data = super().__getitem__(idx)
        # Parent set data["prompt"] = seen[0] from the CSV; swap in a random seen
        # phrasing for this episode (dynamic augmentation, no CSV blow-up).
        if data is not None and self.paraphrase_aug and data.get(self.instr_key):
            seen = self._seen_instructions(data[self.instr_key])
            if seen:
                data["prompt"] = random.choice(seen)
        return data

    def _clamp_num_frames(self, total):
        """num_frames clamped to the clip length, satisfying the VAE temporal
        divisibility rule (n % time_division_factor == time_division_remainder).

        Same logic as the parent ``get_num_frames`` but from an integer count
        instead of a reader — so we never call imageio's ``count_frames()``
        (which scans the whole clip; the parent calls it twice per sample).
        """
        num_frames = self.num_frames
        if total < num_frames:
            num_frames = total
            while num_frames > 1 and num_frames % self.time_division_factor != self.time_division_remainder:
                num_frames -= 1
        return num_frames

    def load_video(self, file_path):
        if file_path.lower().endswith(".gif"):
            return self._load_gif(file_path)
        # decord does ONE batched sparse-frame decode (get_batch) + an O(1)
        # len() — vs imageio's per-frame seeks and 3 full count_frames() scans
        # per sample, which starved the GPU. See build_train_dataloader.
        from decord import VideoReader, cpu

        vr = VideoReader(file_path, ctx=cpu(0))
        total = len(vr)
        num_frames = self._clamp_num_frames(total)
        indices = _uniform_resample_indices(total, num_frames)
        batch = vr.get_batch(indices).asnumpy()  # (N, H, W, 3) RGB uint8
        frames = []
        for arr in batch:
            frame = Image.fromarray(arr)
            frame = self.crop_and_resize(frame, *self.get_height_width(frame))
            frames.append(frame)
        return frames


def build_train_dataset(
    metadata_path,
    num_frames: int = 121,
    height: int = 480,
    width: int = 832,
    repeat: int = 1,
    base_path: str = DATA_DIR,
    data_file_keys=("image", "video"),
    paraphrase_aug: bool = True,
) -> RoboTwinVideoDataset:
    """Configured stage-1 LoRA training dataset over a DiffSynth metadata CSV.

    ``height``/``width`` are a train-time choice (DiffSynth resizes here), so
    override per experiment. ``data_file_keys`` is ("image","video") for TI2V-5B
    (the model derives ``input_image`` from these) — note ``instr`` is NOT a
    file key (it's read lazily for paraphrase sampling, not loaded as media).
    ``paraphrase_aug`` samples a random "seen" instruction per item when the CSV
    carries an ``instr`` column. Paths resolve relative to ``base_path``.
    """
    return RoboTwinVideoDataset(
        base_path=base_path,
        metadata_path=metadata_path,
        num_frames=num_frames,
        height=height,
        width=width,
        repeat=repeat,
        data_file_keys=list(data_file_keys),
        paraphrase_aug=paraphrase_aug,
    )


def build_train_dataloader(
    dataset,
    batch_size: int = 1,
    num_workers: int = 8,
    shuffle: bool = True,
) -> DataLoader:
    """DataLoader mirroring DiffSynth's launch_training_task (utils.py:545).

    ``collate_fn=lambda x: x[0]`` keeps the per-sample dict
    ({image:[PIL], video:[PIL×num_frames], prompt:str}) the training module
    expects; batching is handled inside that module, not here.
    """
    return DataLoader(
        dataset,
        shuffle=shuffle,
        batch_size=batch_size,
        collate_fn=lambda x: x[0],
        num_workers=num_workers,
    )
