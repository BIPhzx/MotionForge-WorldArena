"""Counterfactual multi-instruction data (v2 §5.1 B).

Same first frame, different instructions → different ground truths, forcing the
instruction to be the deciding variable. Repurposed (Action Following removed) to
serve Instruction Following / Semantic Alignment *correctness* — guard
Controllability, not diversity. Keep the volume small.

STUB — implement for stage2 / Controllability (D3-D5).
"""

from typing import List, Dict


def build_counterfactual(scenes: List[Dict], out_dir: str, metadata_csv: str) -> None:
    """Render same-first-frame multi-instruction triples + metadata."""
    raise NotImplementedError
