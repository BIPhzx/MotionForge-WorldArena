#!/usr/bin/env python3
"""将单指标 evaluate.py 输出合并进已有 generated_results.json。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True, help="已有 generated_results.json")
    ap.add_argument("--patch", type=Path, required=True, help="仅含新指标的 results json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    base = json.loads(args.base.read_text(encoding="utf-8"))
    patch = json.loads(args.patch.read_text(encoding="utf-8"))
    for k, v in patch.items():
        base[k] = v

    out = args.out or args.base
    out.write_text(json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"merged {list(patch.keys())} -> {out}")


if __name__ == "__main__":
    main()
