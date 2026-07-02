# third_party/ — vendored upstream code

Code copied verbatim (or lightly trimmed) from upstream so this repo is
self-contained and can be uploaded without the `refs/` checkouts. `motionforge`
resolves these vendored copies first and only falls back to `refs/` if present
(see `motionforge/__init__.py`).

| Dir | Upstream | What | License |
|---|---|---|---|
| `diffsynth/` | [FlowWAM_WorldArena](https://github.com/) (vendored DiffSynth for Wan2.2-TI2V-5B) | Full DiffSynth package — the **only** place the Wan/DiffSynth API is touched (`models/pipeline.py`, `train/`, `data/dataset.py`). | see `diffsynth/LICENSE` |
| `worldarena_metrics/WorldArena/` | [WorldArena](https://github.com/) `video_quality/WorldArena/` | **Motion subset only**: `flow_score`, `dynamic_degree`, `motion_smoothness_metrics` + `utils`/`distributed` + `third_party/{RAFT, VFIMamba}`. Used by the offline-eval red line (`eval/_worldarena.py`). | see `WorldArena_UPSTREAM_README.md` |
| `flowwam/generate_summary.py` | FlowWAM_WorldArena `inference/` | Packs generated `.mp4`s into the submission `summary.json`. | — |
| `seedvr/` | FlowWAM_WorldArena `inference/refiner/SeedVR/` (= [ByteDance-Seed/SeedVR2-3B](https://huggingface.co/ByteDance-Seed/SeedVR2-3B)) | Full SeedVR repo for the **Stage-2 super-res refiner**. Driven by `motionforge/refiner/{runtime,temporal_blend}.py` + `scripts/infer/refine_seedvr.py`. Runs in the dedicated `seedvr` conda env (torch 2.3 + flash_attn), decoupled from the motionforge Stage-1 env. | see `seedvr/LICENSE` |

## Not vendored (deliberately)

The other 12 EWMScore sub-metrics (trajectory / depth / semantic / aesthetic /
…) pull heavy deps (SAM3, DINOv2, Qwen-VL, JEDi). They are not imported by the
current code — only the motion red line is wired — so they stay in `refs/`. If
`eval/metrics.py` is implemented later, vendor the needed metric files then.

## Model weights

No weights live here. RAFT / VFIMamba checkpoints are fetched separately into
`models/eval/` by `motionforge/eval/fetch_weights.sh`.
