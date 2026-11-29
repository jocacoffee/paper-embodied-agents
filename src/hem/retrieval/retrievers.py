"""Retrievers over step-level episodic memory. All score a subset `idx` of corpus steps.

Every retriever sees only agent-permitted information: the memory steps and the probe
(instruction + scene). None uses the task family, gold, or any evaluator field.

- BM25Retriever        lexical baseline over canonical step text
- RecencyRetriever     temporal prior: later in the robot's history = higher
- StructuredRetriever  structured episodic filter: scene / room / mentioned entities / failure salience
- GraphRetriever       spreading activation over a step–entity graph (objects, types, scenes, rooms)
- DenseRetriever       cosine similarity over precomputed embeddings (added once embeddings exist)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from hem.ingestion.ingest import object_type
from hem.memory.store import Corpus

_TOK = re.compile(r"[A-Za-z]+")
_CAMEL = re.compile(r"[A-Z][a-z]+|[A-Z]+(?![a-z])|[a-z]+")


def tokenize(text: str) -> list[str]:
    out = []
    for w in _TOK.findall(text):
        out.append(w.lower())
        parts = _CAMEL.findall(w)
        if len(parts) > 1:
            out += [p.lower() for p in parts]
    return out


@dataclass
class Query:
    instruction: str
    scene: str

    def text(self) -> str:
        return f"[{self.scene}] {self.instruction}"


class _Vocab:
    def __init__(self):
        self.ix: dict[str, int] = {}

    def id(self, t: str, grow: bool = True) -> int | None:
        if t not in self.ix:
            if not grow:
                return None
            self.ix[t] = len(self.ix)
        return self.ix[t]


# ------------------------------------------------------------------------------------- BM25
class BM25Retriever:
    name = "bm25"

    def __init__(self, corpus: Corpus, k1: float = 1.2, b: float = 0.75):
        self.v = _Vocab()
        rows, cols, vals = [], [], []
        for i, (txt, r) in enumerate(zip(corpus.texts, corpus.steps)):
            toks = tokenize(txt) + [f"scene={r['scene']}"]
            tf: dict[int, int] = {}
            for t in toks:
                j = self.v.id(t)
                tf[j] = tf.get(j, 0) + 1
            for j, c in tf.items():
                rows.append(i)
                cols.append(j)
                vals.append(c)
        tf = sp.csr_matrix((vals, (rows, cols)), shape=(len(corpus.texts), len(self.v.ix)), dtype=np.float32)
        dl = np.asarray(tf.sum(1)).ravel()
        df = np.asarray((tf > 0).sum(0)).ravel()
        n = tf.shape[0]
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf = tf.tocoo()
        norm = k1 * (1 - b + b * dl[tf.row] / dl.mean())
        w = tf.data * (k1 + 1) / (tf.data + norm)
        self.W = sp.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape)

    def qvec(self, q: Query) -> np.ndarray:
        vec = np.zeros(len(self.v.ix), dtype=np.float32)
        for t in tokenize(q.instruction) + [f"scene={q.scene}"]:
            j = self.v.id(t, grow=False)
            if j is not None:
                vec[j] += self.idf[j]
        return vec

    def score(self, q: Query, idx: np.ndarray) -> np.ndarray:
        return self.W[idx] @ self.qvec(q)


# ---------------------------------------------------------------------------------- recency
class RecencyRetriever:
    """Temporal prior. Position in the lifelong timeline (idx is chronological)."""

    name = "recency"

    def __init__(self, corpus: Corpus):
        pass

    def score(self, q: Query, idx: np.ndarray) -> np.ndarray:
        return np.arange(len(idx), dtype=np.float32) / max(len(idx), 1)


# ------------------------------------------------------------------------- entity helpers
def _type_vocab(corpus: Corpus) -> set[str]:
    types = set()
    for r in corpus.steps:
        for t in [r["target_type"], r.get("holding_type"), *map(object_type, r["visible"])]:
            if t:
                types.add(t)
        types.add(r["room_type"])
    return types


def query_entities(q: Query, types: set[str]) -> set[str]:
    """Object/room types literally mentioned in the instruction (case-insensitive word match)."""
    words = {w.lower() for w in _TOK.findall(q.instruction)}
    return {t for t in types if t.lower() in words}


# ------------------------------------------------------------------------------ structured
class StructuredRetriever:
    """Structured episodic retrieval: exact filters on scene/room/entities + failure salience.

    score = w_scene*[scene==probe scene] + w_room*[room mentioned] + w_ent*[target/holding type
    mentioned] + w_fail*[step failed]. Weights are fixed a priori (not tuned on test).
    """

    name = "structured"

    def __init__(self, corpus: Corpus, w_scene=4.0, w_room=1.0, w_ent=1.0, w_fail=2.0):
        self.c = corpus
        self.types = _type_vocab(corpus)
        self.scene = np.array([r["scene"] for r in corpus.steps])
        self.room = np.array([r["room_type"] for r in corpus.steps])
        self.ttype = np.array([r["target_type"] or "" for r in corpus.steps])
        self.htype = np.array([r.get("holding_type") or object_type(r["holding"]) or "" for r in corpus.steps])
        self.fail = np.array([not r["success"] for r in corpus.steps], dtype=np.float32)
        self.w = (w_scene, w_room, w_ent, w_fail)

    def score(self, q: Query, idx: np.ndarray) -> np.ndarray:
        ents = query_entities(q, self.types)
        ws, wr, we, wf = self.w
        s = ws * (self.scene[idx] == q.scene)
        s = s + wr * np.isin(self.room[idx], list(ents))
        s = s + we * (np.isin(self.ttype[idx], list(ents)) | np.isin(self.htype[idx], list(ents)))
        return (s + wf * self.fail[idx]).astype(np.float32)


# ----------------------------------------------------------------------------------- graph
class GraphRetriever:
    """Step–entity bipartite graph; 2-hop spreading activation from query entities.

    Entities: object ids and object types (target, holding; visible objects with lower weight),
    scene, room. Edge weights are IDF-normalised so hub entities (e.g. common rooms) spread less.
    Activation is restricted to the memory subset `idx`.
    """

    name = "graph"

    def __init__(self, corpus: Corpus, w_visible: float = 0.3, alpha: float = 0.5):
        self.v = _Vocab()
        self.types = _type_vocab(corpus)
        rows, cols, vals = [], [], []
        for i, r in enumerate(corpus.steps):
            ents: dict[str, float] = {f"scene={r['scene']}": 1.0, f"type={r['room_type']}": 1.0}
            for o, t in ((r["target"], r["target_type"]), (r["holding"], r.get("holding_type"))):
                if o:
                    ents[f"id={o}"] = 1.0
                    ents[f"type={t or object_type(o)}"] = 1.0
            for o in r["visible"]:
                ents.setdefault(f"id={o}", w_visible)
                ents.setdefault(f"type={object_type(o)}", w_visible)
            for e, w in ents.items():
                rows.append(i)
                cols.append(self.v.id(e))
                vals.append(w)
        B = sp.csr_matrix((vals, (rows, cols)), shape=(len(corpus.steps), len(self.v.ix)), dtype=np.float32)
        df = np.asarray((B > 0).sum(0)).ravel()
        self.idf = np.log(B.shape[0] / (1 + df)).clip(min=0).astype(np.float32)
        self.B = (B @ sp.diags(self.idf)).tocsr()
        self.alpha = alpha

    def score(self, q: Query, idx: np.ndarray) -> np.ndarray:
        seed = np.zeros(self.B.shape[1], dtype=np.float32)
        for e in [f"scene={q.scene}", *(f"type={t}" for t in query_entities(q, self.types))]:
            j = self.v.id(e, grow=False)
            if j is not None:
                seed[j] = 1.0
        Bs = self.B[idx]
        hop1 = Bs @ seed  # steps touching query entities
        if hop1.sum() == 0:
            return hop1
        ent2 = Bs.T @ (hop1 / hop1.sum())  # entities co-occurring with those steps
        ent2 = ent2 / (np.linalg.norm(ent2) + 1e-9)
        hop2 = Bs @ ent2
        return (hop1 / (hop1.max() + 1e-9) + self.alpha * hop2 / (hop2.max() + 1e-9)).astype(np.float32)


# ----------------------------------------------------------------------------------- dense
class DenseRetriever:
    name = "dense"

    def __init__(self, corpus: Corpus, step_emb: np.ndarray, embed_query):
        assert step_emb.shape[0] == len(corpus.steps)
        self.E = step_emb / (np.linalg.norm(step_emb, axis=1, keepdims=True) + 1e-9)
        self.embed_query = embed_query

    def score(self, q: Query, idx: np.ndarray) -> np.ndarray:
        qv = self.embed_query(q.text())
        qv = qv / (np.linalg.norm(qv) + 1e-9)
        return self.E[idx] @ qv
