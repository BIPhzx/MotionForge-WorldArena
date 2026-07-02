"""加载 config/paths.yaml。"""
from __future__ import annotations

from pathlib import Path

import yaml

PKG_ROOT = Path(__file__).resolve().parent.parent
PATHS_YAML = PKG_ROOT / "config" / "paths.yaml"


def load_paths() -> dict:
    with open(PATHS_YAML, encoding="utf-8") as f:
        return yaml.safe_load(f)


def upstream_root() -> Path:
    p = Path(load_paths()["upstream_root"])
    if not p.is_dir():
        raise FileNotFoundError(f"upstream not found: {p}")
    return p.resolve()


def models_root() -> Path:
    return Path(load_paths()["models_root"]).resolve()


def third_party_root() -> Path:
    return Path(load_paths()["third_party"]).resolve()
