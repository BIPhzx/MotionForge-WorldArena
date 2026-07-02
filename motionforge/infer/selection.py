"""best-of-N selection (v2 §8.3).

Generate N candidates per episode (varying seed / cfg / sigma_shift) and pick
the best by a MOTION-WEIGHTED proxy. The proxy reuses the offline Motion metrics
so eval and selection cannot drift — and deliberately is NOT the official
extractor (avoid reward-hacking / overfit to the judge).

STUB — implement during the best-of-N stage (D9-D10).
"""

from typing import List, Dict


def motion_aware_score(video_path: str, prompt: str) -> float:
    """Selection proxy: Motion-dominant (Flow/Dynamic/Smoothness) + IF/SA.

    Reuses motionforge.eval.motion (and optionally eval.vlm_judge). Returns a
    scalar where higher = better for the leaderboard.
    """
    raise NotImplementedError


def select_best(candidates: List[Dict], prompt: str) -> Dict:
    """Pick the highest-scoring candidate.

    Parameters
    ----------
    candidates : list of {"video_path": str, "meta": dict}
    prompt : str

    Returns
    -------
    The chosen candidate dict.
    """
    raise NotImplementedError
