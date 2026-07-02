# MotionForge

**LoRA domain-adaptation of [Wan2.2-TI2V-5B](https://github.com/Wan-Video/Wan2.2) for the
WorldArena embodied-world-model benchmark (Track-1 / EWMScore), with a full GT-free
EWMScore evaluation harness.**

MotionForge adapts a general image+text-to-video foundation model to robot-manipulation
video (RoboTwin 2.0) and scores it against [WorldArena](https://github.com/). The codebase
is organized as an importable library (`motionforge`) + thin shell launchers + YAML configs,
with a single Wan/DiffSynth touch-point and all imported upstream code vendored under
`third_party/`.

> **Status: the Wan2.2-TI2V-5B + lightweight-LoRA line is ARCHIVED (2026-06-26).**
> Best LoRA result **EWMScore-proxy 57.24** (11-dim, 1000-ep test); see [Results](#results).
> The approach is **capacity-bound at 5B**; successor directions (A14B / VACE / FlowWAM) are
> scoped in [Successor directions](#successor-directions). The eval harness, data pipeline,
> and training stack below remain fully usable.
>
> **Post-archival experiments (2026-06-30 · 2026-07-02):**
> - A decoupled **SeedVR2 Stage-2 super-res** refiner over the LoRA champion lifts the proxy to
>   **59.40** (+2.16, 1000-ep test) — driven by `image_quality` 36→51 and `perspectivity` 86→93.
>   This is the **current champion**; SR is orthogonal to the base and stacks on anything.
> - A 5B **full-parameter fine-tune** (`step-42000`, clean50 + randomized500) **underperforms the
>   LoRA champion: 55.75 < 57.24** (1000-ep test) — the 11:1 randomized500 visual domain shift
>   hurts the fixed-scene test. See [Results](#results).
> - **Full-FT vs LoRA — settled (2026-07-02): full-FT physics breakage is an INIT problem, not
>   intrinsic, but full-FT still cannot beat LoRA.** From-base full-FT crashes physics (val250
>   trajectory 13–18); but starting from the **LoRA-merged** DiT, physics HOLDS ≥ LoRA at both
>   `lr5e-6` (→step-6000: traj 39.9/depth 93.0) and `lr2e-5` (4×, →step-2500: traj 38.9/depth 92.5
>   — good init is robust even to 4× LR). Yet headroom (`instruction_following`/`interaction`) stays
>   **flat vs LoRA at every LR (+0.04–0.07, noise-level)** — full-FT just reproduces LoRA at 10 GB-
>   checkpoint cost. **Conclusion: headroom is data/capacity-bound, not method/LR-bound; the 5B
>   full-FT line is closed. Real levers = A14B capacity or data diversity.** See [Results](#results).

## What actually works (read this first)

The project went through a real adapt → measure loop. The honest, measured picture:

- **LoRA domain-adaptation is a large, broad win** over raw Wan2.2 (val 24-ep mean
  38.8 → 55.1, +16.3): it teaches RoboTwin task semantics — **instruction-following +44**,
  **interaction-quality +33** — rather than trading anything away.
- **Motion does not collapse** (the original worry): flow/dynamic/smoothness all *rise* under
  LoRA. On the 1000-ep test set flow/dynamic are nonetheless low (~20/~31) — this is
  **test-set-intrinsic** (the held-out episodes are quasi-static), not fixable by prompt or
  checkpoint (both tested and ruled out).
- **The plateau is capacity (5B), not architecture or data-loader.** rank-128 LoRA on the full
  clean set tops out at ~57. `image`/`aesthetic`/`photometric` are sim-render capped/floor.
- **Methodology lesson:** 24-episode val differences ≤~2 pts are **noise** — gate checkpoint /
  knob selection on the full 1000-ep test (or ≥150–250 GT-val), never on 24.

## Installation

```bash
pip install -r env/requirements.txt
pip install -e .                                       # makes `motionforge` importable
pip install flash-attn --no-build-isolation && pip install xfuser   # diffusion backend deps

# Base model weights (~33 GB) — generation/training env
modelscope download --model Wan-AI/Wan2.2-TI2V-5B --local_dir ./models/Wan-AI/Wan2.2-TI2V-5B

# Weights for the local motion red-line (RAFT + VFIMamba) → models/eval/
bash motionforge/eval/fetch_weights.sh
```

Two conda environments are used (kept separate to avoid dependency conflicts):
- **`motionforge`** — generation + training (Wan/DiffSynth).
- **`worldarena_metrics`** — the full 11-dim eval; needs `export LD_LIBRARY_PATH=$CONDA_PREFIX/lib`.
  See `third_party/worldarena_eval/` (config in `config/paths.yaml`).

Python ≥ 3.10, CUDA GPU(s). Multi-GPU generation/training/eval use 🤗 `accelerate`
(configs in `env/accelerate/`: `ddp.yaml`, `zero2.yaml`, `zero3.yaml`).

## Workflow

### 1. Data preparation — RoboTwin 2.0 → training set
```bash
python -m motionforge.data.prepare_robotwin \
    --robotwin-root /path/to/RoboTwin2.0/dataset --out data/robotwin_clean50
```
Selectively extracts `video/` + `instructions/` from the root-owned `clean_50` zips, decodes
first frames, computes per-episode optical-flow scores, drops the most static clips, and emits
`meta/metadata_stage1.csv` (DiffSynth `image,video,prompt` + an `instr` column for paraphrase
augmentation) and `meta/metadata_val_gt.csv`. See [Dataset facts](#dataset-facts).

### 2. LoRA training
```bash
bash scripts/train/stage1.sh                          # reads configs/train/stage1_lora.yaml
bash scripts/train/stage1.sh --lora_rank 24 --learning_rate 5e-5   # one-off CLI override
```
Each experiment **is** a YAML in `configs/train/` (loaded via `--config`; any CLI flag
overrides). `trainable_models` left unset → LoRA-only; set it to `dit` to full-fine-tune.
`stage1_r128_full.yaml` is the recipe that produced the best LoRA result.

**Full-parameter fine-tune** (whole DiT, no LoRA) — `configs/train/stage1_full_ft.yaml`
(`trainable_models: dit`, lr 1e-5, combined clean50 + randomized500 = 24300 rows), 8-GPU DDP:
```bash
bash scripts/train/full_ft.sh                                                  # from scratch
bash scripts/train/full_ft.sh --resume_checkpoint ckpt/stage1_full_ft/step-42000.safetensors
```
Each checkpoint is the full ~10 GB bf16 DiT; `--resume_step` is parsed from the filename
(`train.py`). Keep eval/generation **off the box while training** — co-resident jobs OOM-killed
a prior run. Each ~10 GB file → prune early steps as you go.

### 3. Generation
```bash
# raw zero-shot baseline
bash scripts/infer/run_raw_baseline.sh <test_dataset_dir> 0,1,2,3,4,5,6,7
# with a trained LoRA (cfg/sigma/seed via env vars; see the script header)
MODEL_NAME=step-10000 CFG_SCALE=7.0 \
  bash scripts/infer/run_lora.sh data/worldarena_track1 ckpt/stage1_r128_full/step-10000.safetensors 0,1,2,3
# with a full-FT checkpoint (loads via build_pipeline(..., full_dit_ckpt=...))
MODEL_NAME=step-42000 OUTPUT_DIR=outputs/eval/test_step42000 \
  bash scripts/infer/run_full_ft.sh data/worldarena_track1 ckpt/stage1_full_ft/step-42000.safetensors 0,1,2,3,4,5,6,7
```
All call `accelerate launch -m motionforge.infer.generate` (121 frames, first-frame
conditioning, 640×480). Output: `<out>/<model>_test/episode{N}.mp4`. `run_full_ft.sh` passes
`--full_dit_ckpt`; `run_lora.sh` passes `--lora_path` (mutually exclusive in `build_pipeline`).

### 4. Evaluation
**Full 11-dim GT-free EWMScore proxy** (primary metric — 8 `evaluate.py` dims + 3 Qwen3-VL
judge dims, ported into `third_party/worldarena_eval/`):
```bash
# 1000-ep test set, sharded across GPUs, auto-merged to one report
bash scripts/eval/score_testset_11dim.sh \
  --videos outputs/eval/<run>/<model>_test --eval-base outputs/eval/wa11_test/<model> \
  --model-name <model> --episodes-total 1000 --gpus 1,2,3,4,5,6
# small/val checkpoint sweep
bash scripts/eval/score_ckpt_11dim.sh --videos <dir> --eval-root <dir> --model-name <m> --episodes 0-23 ...
```
Report → `plan_eval_report_merged.json` (`.metrics.leaderboard_display` = 11 dims 0–100,
`.per_episode`).

**15-dim eval with GT** (val250 split — adds the 4 GT-only dims JEPA / semantic-alignment /
trajectory-accuracy / depth-accuracy; needs the GT set `data/robotwin_clean50/val_worldarena_gt`):
```bash
bash scripts/eval/_run_B_val250_baseline_15d.sh \
  --videos outputs/eval/<run>/<model>_test --eval-root outputs/eval/wa15_<run> \
  --model-name <model> --gpus <nogt>,<gt>,<vlm>
```
Mirrors the vendored `run_official_repro.sh` 6-step pipeline (prepare → no_gt 8-dim ∥ Qwen3-VL
3-dim → SAM3 tracking gen+GT → trajectory/depth/semantic → JEPA → finalize). SAM3 tracking is the
single-GPU bottleneck; `scripts/eval/_shard_tracking_val42k.sh` pre-computes it episode-sharded
across idle GPUs (resumable — the in-pipeline step then skips). Report →
`plan_eval_report.json` / `metric_summary_15d.json` (15 dims 0–100). Note: `evaluate.py` does not
merge across calls (`--overwrite` rewrites, else skips), so the driver preserves no_gt(8) +
with_gt(3) and merges them back into the single `generated_results.json` that aggregation reads.

**Local motion red-line** (fast, GT-free, flow/dynamic/smoothness only) — useful as a cheap
sanity gate, but note flow/dynamic are *misleading* as a quality signal here (see findings):
```bash
python -m motionforge.eval.run_motion --videos <dir> --out outputs/eval/<run>.json \
       [--baseline outputs/eval/baseline_motion.json]
```

### 5. Submission packaging
```bash
python -c "from motionforge.infer.submit import package_submission as p; \
           p('outputs/eval/<run>', 'data/worldarena_track1', '<model>')"
```
Wraps the vendored FlowWAM `generate_summary.py` → `summary.json`.

## Results

Best checkpoint: **`ckpt/stage1_r128_full/step-10000.safetensors`** (rank-128 LoRA, full
clean-50 data, paraphrase aug), generated at cfg 5.0 / sigma 5.0.

**11-dim EWMScore proxy, 1000-ep WA Track-1 test — mean 57.24:**

| strong | | weak (capped / test-intrinsic) | |
|---|---:|---|---:|
| background_consistency | 88.2 | interaction_quality | 67.1 |
| perspectivity | 86.2 | aesthetic_quality | 37.8 |
| subject_consistency | 80.7 | image_quality | 36.0 |
| instruction_following | 76.7 | dynamic_degree | 31.4 |
| motion_smoothness | 74.0 | photometric_consistency | 31.0 |
| | | flow_score | 20.4 |

**LoRA vs raw Wan2.2** (val 24-ep, the only head-to-head): mean 38.8 → 55.1 (+16.3);
biggest gains instruction_following +44.2, interaction_quality +33.3, background +21.7,
subject +21.1, dynamic +17.9, flow +15.6, smoothness +13.5; only image_quality −2.2.

> The 11-dim proxy is **11 of WorldArena's 15** sub-metrics (missing JEPA, semantic-alignment,
> trajectory-accuracy, depth — these need GT). It is **not** directly comparable to the public
> 15-dim leaderboard (70+).

### Post-archival experiments (2026-06-30)

**SeedVR2 Stage-2 super-res** over the LoRA champion, 1000-ep test 11-dim — **57.24 → 59.40 (+2.16)**:

| real gains | Δ | regressions / inflated | Δ |
|---|---:|---|---:|
| image_quality 36.0→50.9 | **+14.9** | photometric_consistency 31.0→25.9 | −5.1 |
| perspectivity 86.2→93.1 | +6.9 | motion_smoothness 74.0→72.4 | −1.6 |
| aesthetic_quality 37.8→40.7 | +2.9 | flow/dynamic +1–2 (resolution-inflated, not real) | — |
| interaction_quality 67.1→68.5 | +1.4 | | |

Decoupled refiner (own `seedvr` env, vendored `third_party/seedvr`): Stage-1 640×480 mp4 →
SeedVR2-3B restore → α-blend → 24 fps. Scripts `scripts/infer/run_refine.sh` / `refine_seedvr.py`.

**Full-parameter fine-tune `step-42000`** (clean50 + randomized500, lr 1e-5), 1000-ep test 11-dim —
**57.24 → 55.75 (−1.49)**. Up: photometric +8.9, perspectivity +1.0, image +1.0; down:
flow −7.2, IF −4.9, dynamic −4.7, smoothness −3.7, background −3.3, subject −2.7. On the val250
GT dims it is also clearly worse than the LoRA baseline (trajectory 37.2→18.5, depth 91.0→82.6,
IF 71.4→59.2). **Conclusion:** at this checkpoint full-FT loses to LoRA — the 11:1 randomized500
domain shift drags down the fixed-scene test (a curated clean-heavy mix is the open lever, see
[Successor directions](#successor-directions)). `step-42000` is an OOM-interrupted mid-run
checkpoint, not a converged endpoint.

**Full-FT vs LoRA — the decisive follow-up (2026-07-02, val250 same operating point).** The
`step-42000` loss above conflated two variables (from-base init + domain-shifted data). Isolating
them settled it:

- *Physics breakage is an INIT problem, not intrinsic to full-FT.* Every **from-base** full-FT
  crashes val250 physics by step-2000 (combined-data 13.1, clean50 `lr1e-5` 14.9, partial-freeze
  13.5, `step-42000` 18.5) — the first ~2000 full-rank steps warp the base's rigid-scene /
  embodiment priors. But merging the LoRA into the base first (`scripts/infer/merge_lora_to_dit.py`
  → `ckpt/merged_lora10k`, reproduces LoRA at traj 38.4/depth 91.6) and training full-param from
  *there* **preserves physics ≥ LoRA**: `lr5e-6` → step-6000 traj 39.9/depth 93.0; even `lr2e-5`
  (4×) → step-2500 traj 38.9/depth 92.5 (LoRA anchor 37.2/91.0). The good init is robust even to 4× LR.
- *But full-FT still cannot beat LoRA — headroom is data/capacity-bound.* The dims with real
  headroom (`instruction_following`/`interaction_quality`, VLM 1–5) stay flat vs the LoRA anchor
  (IF 3.572 / interaction 3.324) at **every** LR: `lr5e-6` step-6000 → 3.612 / 3.364;
  `lr2e-5` step-2500 → 3.644 / 3.372 — i.e. **+0.04–0.07, noise-level**. A more-expressive
  full-param model on the same clean50 just reproduces LoRA at 10 GB-checkpoint cost.

**Verdict: the 5B full-FT line is closed as a way to beat LoRA.** Headroom is bounded by capacity
(5B) and data diversity (clean50's 50 tasks), not by LoRA-vs-full-FT or by learning rate. Champion
stays **LoRA + SeedVR2 SR (59.40)**; the real levers are A14B capacity or richer data (see
[Successor directions](#successor-directions)). Repro: `scripts/eval/{_run_b3.sh,_run_b3_extend.sh,
_run_b3_hilr.sh}` (train-from-good-init + early physics gate) and `scripts/eval/_shard_vlm.sh`
(8-GPU sharded VLM, ~N× faster than upstream single-GPU `VLM_judge.py`).

## Dataset facts

- **Training source:** RoboTwin 2.0, `aloha-agilex_clean_50` (50 tasks × 50 episodes = 2500;
  used as 2250 train / 250 GT-val after a 45/5 per-task split, ~225 static clips dropped).
- **Available but unused:** `aloha-agilex_randomized_500` (50 × 500 = **25000** domain-randomized
  video episodes) — a successor-track lever (visual domain shift vs the clean test).
- **WorldArena Track-1 test:** a **separate 1000-episode** benchmark (`fixed_scene_task`,
  `episode1–1000`, first-frame + single instruction; GT held server-side). Verified 0/1000 pixel
  overlap with training → task-specific adaptation is well-posed.

## Project structure

```
motionforge/        # importable library — all first-party logic
  data/             # RoboTwin prep (extract, filters, metadata, prepare_robotwin), dataset.py
  models/           # pipeline.py — the single Wan/DiffSynth API wrapper (build_pipeline)
  eval/             # local motion red-line (motion/redline/run_motion), ewmscore formula
  infer/            # generate.py (multi-GPU gen), submit.py (packaging), build_val_inputs.py
  train/            # train.py + wan_lora_module.py (LoRA / full-FT entry over DiffSynth)
  utils/            # paths, video I/O
scripts/            # thin launchers: data/ train/ eval/ infer/
configs/            # YAML hyper-parameters: data/ train/ infer/ eval/
env/                # requirements.txt + accelerate configs
third_party/        # vendored upstream (diffsynth, worldarena_eval, flowwam) — see third_party/README.md
notes/              # work logs
models/ data/ ckpt/ outputs/   # runtime artifacts (gitignored)
```

## Component status

| Component | State |
|---|---|
| Pipeline wrapper (`models/pipeline.py`) | ✅ implemented (LoRA + full-FT-DiT load via `lora_path` / `full_dit_ckpt`) |
| Data prep (`data/extract,filters,metadata,prepare_robotwin,dataset`) | ✅ implemented |
| LoRA / full-FT training (`train/`, `scripts/train/{stage1,full_ft}.sh`, `--resume_checkpoint`) | ✅ runnable |
| Generation (`infer/generate.py`, `run_raw_baseline.sh`, `run_lora.sh`, `run_full_ft.sh`) | ✅ implemented |
| 11-dim GT-free EWMScore eval (`third_party/worldarena_eval`, `scripts/eval/score_*_11dim.sh`) | ✅ implemented |
| 15-dim eval with GT (`scripts/eval/_run_B_val250_baseline_15d.sh`, `_shard_tracking_val42k.sh`) | ✅ runnable (val250 + GT) |
| SeedVR2 Stage-2 super-res refiner (`scripts/infer/run_refine.sh`, `refine_seedvr.py`, `seedvr` env) | ✅ implemented |
| Local motion red-line (`eval/motion.py`, `redline.py`, `run_motion.py`) | ✅ implemented |
| Submission packaging (`infer/submit.py`) | ✅ implemented |
| Dynamic anchor (`data/anchor.py`), counterfactual data (`data/counterfactual.py`) | 🚧 scaffold (not implemented) |
| best-of-N selection / cfg-σ sweep (`infer/selection.py`, `run_sweep.sh`, `run_best_of_n.sh`) | 🚧 scaffold (not implemented) |
| Stage-2 / Controllability (`scripts/train/stage2.sh`) | 🚧 scaffold (not implemented) |

🚧 items are pre-archival scaffolding (interfaces only); kept because they seed the successor track.

## Successor directions

The 5B line plateaued capacity-bound, and full-FT (any LR) was shown to only tie LoRA on the same
clean50 data (see [Results](#results)) — so headroom now needs **more capacity or more diverse
data**, not another 5B training-recipe tweak. Scoped (not started):
- **Add data diversity on the 5B base** — a curated clean + *dynamic-filtered* randomized mix
  (25000 pool) with anchor self-distillation + clean-anneal. The lever here is the **added data**
  (clean50 alone is exhausted), not full-FT per se; if trained full-param, use the now-validated
  safe recipe (LoRA-merged init + gentle LR keeps physics intact — see [Results](#results)). Still
  gated by 5B capacity, so lower-priority than A14B.
- **Switch base to Wan2.2-A14B** (MoE, ~3–5× capacity) — the highest-leverage move for the
  capacity-bound headroom dims (IF/interaction). LoRA fits comfortably on 8×H200; full-FT fits via
  ZeRO-3. Note A14B uses Wan2.1-VAE (≠ TI2V-5B's VAE) → full restart.
- **VACE control** (depth/pose/trajectory) — only exists for A14B, not 5B.
- **FlowWAM** action-conditioned dual-stream (`refs/FlowWAM_WorldArena/`, same 5B base) — full
  training code present but needs a SAPIEN robot-only render pipeline (URDFs) we have not set up.

## Design principles

- **No proprietary-model distillation** — closed-source generator outputs are not used as data.
- **No metric gaming** — eval extractors measure, they are never a training loss.
- **Single verified backend touch-point** — Wan/DiffSynth calls go through `models/pipeline.py`,
  checked against vendored `third_party/diffsynth/`, never written from memory.
- **Gate on signal, not noise** — checkpoint/knob decisions use full-test (or ≥150–250-ep) evals.

## Acknowledgements

Builds on [Wan2.2-TI2V-5B](https://github.com/Wan-Video/Wan2.2),
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), the RoboTwin 2.0 benchmark,
and the WorldArena evaluation suite (VBench / EWMBench / WorldScore / EvalCrafter / JEDI).
Vendored components and licenses: [`third_party/README.md`](./third_party/README.md).

## License

Vendored third-party code retains its upstream license (see `third_party/README.md`). Add a
top-level `LICENSE` for the first-party MotionForge code before any public release.
