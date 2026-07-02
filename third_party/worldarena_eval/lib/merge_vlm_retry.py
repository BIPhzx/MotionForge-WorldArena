#!/usr/bin/env python3
"""将 VLM 补跑结果合并进 wow_gen_summary_val_all_intern.json。"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

EP_RE = re.compile(r"episode(\d+)", re.I)


def ep_of(item: dict) -> int | None:
    m = EP_RE.search(item.get("video", ""))
    return int(m.group(1)) if m else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", type=Path, required=True)
    ap.add_argument("--retry", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    merged: list[dict] = json.loads(args.merged.read_text(encoding="utf-8"))
    by_ep = {ep_of(x): x for x in merged if ep_of(x) is not None}
    updated = 0
    for retry_path in args.retry:
        retry: list[dict] = json.loads(retry_path.read_text(encoding="utf-8"))
        for item in retry:
            ep = ep_of(item)
            if ep is None:
                continue
            if item.get("metrics") and not item.get("error"):
                by_ep[ep] = item
                updated += 1

    out_list = [by_ep[k] for k in sorted(by_ep)]
    out = args.out or args.merged
    out.write_text(json.dumps(out_list, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = sum(1 for x in out_list if x.get("metrics") and not x.get("error"))
    print(json.dumps({"out": str(out), "updated": updated, "total": len(out_list), "ok": ok}, indent=2))


if __name__ == "__main__":
    main()
