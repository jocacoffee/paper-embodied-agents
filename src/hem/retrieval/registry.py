"""Build retrieval components by name and score fused systems (shared by retrieval + generation runs)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from hem.memory.store import ROOT, Corpus
from hem.retrieval.fusion import cascade, rrf
from hem.retrieval.retrievers import (
    BM25Retriever,
    DenseRetriever,
    GraphRetriever,
    Query,
    RecencyRetriever,
    StructuredRetriever,
)


def _dense(corpus: Corpus):
    from hem.llm.client import LLMClient

    cli = LLMClient()
    path = ROOT / f"experiments/cache/step_emb_{cli.embed_model.replace('/', '_')}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/embed_corpus.py first")
    z = np.load(path)
    digest = hashlib.sha256("\n".join(corpus.texts).encode()).hexdigest()
    if str(z["texts_sha256"]) != digest:
        raise ValueError("embeddings are stale (corpus texts changed): rerun scripts/embed_corpus.py")
    return DenseRetriever(corpus, z["E"], lambda t: cli.embed([t], is_query=True)[0])


def _semantic(corpus: Corpus, mode: str = "dense", ground: bool = True):
    from hem.memory.semantic import SemanticRetriever

    return SemanticRetriever(corpus, mode=mode, ground=ground)


FACTORIES = {
    "bm25": BM25Retriever,
    "recency": RecencyRetriever,
    "structured": StructuredRetriever,
    "structured_nofail": lambda c: StructuredRetriever(c, w_fail=0.0),  # ablation: no failure salience
    "graph": GraphRetriever,
    "dense": _dense,
    "semantic": _semantic,
    "semantic_lex": lambda c: _semantic(c, "lexical"),  # ablation: lessons without embeddings
    "semantic_noground": lambda c: _semantic(c, ground=False),  # ablation: no location verification
}


OPS = {"cascade", "rrf"}


def _leaves(spec) -> set[str]:
    if isinstance(spec, str):
        return set() if spec in OPS else {spec}
    return set().union(*(_leaves(x) for x in spec)) if spec else set()


def components_needed(systems: dict[str, list]) -> list[str]:
    return sorted(set().union(*(_leaves(cs) for cs in systems.values())))


def build(corpus: Corpus, names: list[str]) -> dict:
    return {n: FACTORIES[n](corpus) for n in names}


def fuse(spec, cache: dict[str, np.ndarray], rrf_k: int, tiebreak: np.ndarray) -> np.ndarray:
    """spec: c | [c] | [c1, c2, ...] (RRF) | ["cascade", primary, secondary...] | ["rrf", sub1, sub2, ...]
    where every element may itself be a nested spec (e.g. ["rrf", ["cascade", "structured", "bm25"], "dense"])."""
    if isinstance(spec, str):
        return np.asarray(cache[spec], dtype=np.float64)
    if spec[0] == "cascade":
        return cascade(fuse(spec[1], cache, rrf_k, tiebreak), [fuse(c, cache, rrf_k, tiebreak) for c in spec[2:]])
    parts = spec[1:] if spec[0] == "rrf" else spec
    if len(parts) == 1:
        return fuse(parts[0], cache, rrf_k, tiebreak)
    return rrf([fuse(c, cache, rrf_k, tiebreak) for c in parts], rrf_k, tiebreak)
