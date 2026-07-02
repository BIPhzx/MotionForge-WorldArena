"""Trimmed WorldArena metrics package (motion subset only).

Upstream ``WorldArena/__init__.py`` eagerly imports all 15 metrics (pulling
scipy / depth-anything / qwen-vl / …). We vendor only the three motion metrics
used by the training red line — flow_score, dynamic_degree,
motion_smoothness_metrics — so this ``__init__`` is intentionally empty and the
submodules are imported directly (see motionforge/eval/_worldarena.py).
"""
