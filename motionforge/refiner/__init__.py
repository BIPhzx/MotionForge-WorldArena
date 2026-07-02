"""Stage-2 SeedVR2 refiner (vendored from FlowWAM).

Thin wrappers around the vendored SeedVR repo under ``third_party/seedvr/``:

    from motionforge.refiner.runtime import load_runner, refine_clip
    from motionforge.refiner.temporal_blend import blend_arrays

See ``scripts/infer/refine_seedvr.py`` for the batch entrypoint. These run in
the dedicated ``seedvr`` conda env (torch 2.3 + flash_attn), NOT the motionforge
env — the Stage-1 Wan pipeline and Stage-2 refiner are intentionally decoupled.
"""
