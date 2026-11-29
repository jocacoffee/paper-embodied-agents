"""Retrieval metrics against gold evidence steps, plus paired bootstrap CIs."""
from __future__ import annotations

import numpy as np

from hem.retrieval.fusion import ranks


def gold_ranks(scores: np.ndarray, gold_mask: np.ndarray, tiebreak: np.ndarray | None = None) -> np.ndarray:
    """1-based ranks of the gold items."""
    return ranks(scores, tiebreak)[gold_mask] + 1


def query_metrics(
    scores: np.ndarray, gold_mask: np.ndarray, ks=(1, 5, 10, 20), tiebreak: np.ndarray | None = None
) -> dict[str, float]:
    gr = np.sort(gold_ranks(scores, gold_mask, tiebreak))
    m = {f"R@{k}": float((gr <= k).sum() / len(gr)) for k in ks}  # fraction of gold steps in top-k
    m.update({f"Hit@{k}": float(gr[0] <= k) for k in ks})  # any gold step in top-k
    m["MRR"] = float(1.0 / gr[0])
    dcg = sum(1.0 / np.log2(r + 1) for r in gr if r <= 10)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(gr), 10)))
    m["nDCG@10"] = float(dcg / idcg)
    return m


def bootstrap_ci(values: np.ndarray, n: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_p(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> float:
    """Two-sided p-value for mean(a - b) != 0 by paired bootstrap (percentile sign test)."""
    d = a - b
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(min(p, 1.0))
