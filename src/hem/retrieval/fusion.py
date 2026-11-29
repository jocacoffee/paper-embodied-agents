"""Rank fusion. RRF (Cormack et al., 2009) and a min-max normalised score sum as an alternative."""
from __future__ import annotations

import numpy as np


def ranks(scores: np.ndarray, tiebreak: np.ndarray | None = None) -> np.ndarray:
    """0-based rank of each item (0 = best). Ties broken by `tiebreak` (lower = better).

    Pass a seeded random permutation as `tiebreak` to avoid favouring timeline position.
    """
    tb = np.arange(len(scores)) if tiebreak is None else tiebreak
    order = np.lexsort((tb, -scores))
    r = np.empty(len(scores), dtype=np.int64)
    r[order] = np.arange(len(scores))
    return r


def rrf(score_lists: list[np.ndarray], k: int = 60, tiebreak: np.ndarray | None = None) -> np.ndarray:
    return sum(1.0 / (k + 1 + ranks(s, tiebreak)) for s in score_lists)


def cascade(primary: np.ndarray, secondary: list[np.ndarray]) -> np.ndarray:
    """Filter-then-rank: `primary` defines the order; `secondary` (min-max normalised, summed and
    squashed into [0, 0.5)) only reorders items whose primary scores differ by < 0.5.

    Intended for a primary with integer-spaced levels (the structured retriever).
    """
    sec = minmax_sum(secondary) / max(len(secondary), 1) * 0.499 if secondary else 0.0
    return primary.astype(np.float64) + sec


def minmax_sum(score_lists: list[np.ndarray]) -> np.ndarray:
    out = np.zeros_like(score_lists[0], dtype=np.float64)
    for s in score_lists:
        lo, hi = s.min(), s.max()
        out += (s - lo) / (hi - lo) if hi > lo else 0.0
    return out
