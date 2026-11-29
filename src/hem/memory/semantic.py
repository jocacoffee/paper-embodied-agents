"""Semantic memory: failure events -> lessons (LLM) -> consolidated knowledge (deterministic).

Level 1 (episodic -> lesson, LLM, cached, built once over the whole pool):
  for every failed step, the LLM reads ONLY the canonical text of a temporal window around it
  (permitted observations) and writes a lesson with provenance (source step uid + window uids).
  The lesson separates what was OBSERVED from what is INFERRED (`general_rule`).

Level 2 (lessons -> consolidated items, no LLM, built per memory subset):
  lessons sharing the same normalised `correct_location` are grouped; support = #lessons.
  Only lessons whose source step is in the current memory are used (no cross-subset leakage).

SemanticRetriever scores lessons (dense similarity to the probe if embeddings are available,
else BM25 over lesson text), boosts by group support, and propagates the score to the lesson's
source step, so it can be evaluated and fused like any step-level retriever.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np

from hem.ingestion.ingest import object_type
from hem.memory.store import ROOT, Corpus

LESSONS_PATH = ROOT / "data/processed/lessons.jsonl"
WINDOW_BEFORE, WINDOW_AFTER = 3, 4

SYSTEM = (
    "You are the memory module of a household robot. You convert one past experience into a short, "
    "reusable lesson. Use ONLY the steps given. Never invent objects, locations or outcomes that are not in "
    "the steps. Separate what was observed from what you infer. Answer with a single JSON object."
)

USER_TMPL = """Experience (chronological steps in one room; the step marked >>> failed):
{steps}

Return JSON with keys:
"observed": one sentence stating exactly what failed and why (from the feedback message), naming the exact object id in <...>,
"object_types": list of object types involved (as written in the steps),
"failed_target": the object type the failed action targeted,
"correct_location": the receptacle type where the robot successfully put the SAME held object right after the failure, or null if the steps do not show one (a room is never a location),
"general_rule": one sentence generalising the lesson to similar objects/situations (an inference; do not mention keys, tools or objects absent from the steps),
"confidence": "high" | "medium" | "low"."""


@dataclass
class Lesson:
    lesson_id: str
    source_uid: str
    window_uids: list[str]
    episode_id: str
    scene: str
    room_type: str
    observed: str = ""
    object_types: list[str] = field(default_factory=list)
    failed_target: str | None = None
    correct_location: str | None = None
    general_rule: str = ""
    confidence: str = "low"
    parse_ok: bool = False

    def text(self) -> str:
        loc = f" Correct location: {self.correct_location}." if self.correct_location else ""
        return f"[{self.room_type}] {self.observed}{loc} Rule: {self.general_rule}"


def failure_events(corpus: Corpus) -> list[int]:
    return [i for i, r in enumerate(corpus.steps) if not r["success"]]


def window(corpus: Corpus, i: int) -> list[int]:
    """Steps around the failure, same episode and same scene (room changes are not part of the event)."""
    a, b = corpus.ep_ranges[corpus.steps[i]["episode_id"]]
    sc = corpus.steps[i]["scene"]
    return [j for j in range(max(a, i - WINDOW_BEFORE), min(b, i + WINDOW_AFTER + 1)) if corpus.steps[j]["scene"] == sc]


def render_window(corpus: Corpus, i: int) -> str:
    return "\n".join((">>> " if j == i else "    ") + corpus.texts[j] for j in window(corpus, i))


def extract_lesson(corpus: Corpus, i: int, llm) -> Lesson:
    from hem.llm.client import parse_json

    r = corpus.steps[i]
    les = Lesson(
        lesson_id=f"L:{r['uid']}",
        source_uid=r["uid"],
        window_uids=[corpus.steps[j]["uid"] for j in window(corpus, i)],
        episode_id=r["episode_id"],
        scene=r["scene"],
        room_type=r["room_type"],
    )
    reply = llm.chat(SYSTEM, USER_TMPL.format(steps=render_window(corpus, i)), max_tokens=300, tag="lesson")
    js = parse_json(reply)
    if js:
        les.observed = str(js.get("observed", ""))[:400]
        les.object_types = [str(t) for t in (js.get("object_types") or [])][:8]
        les.failed_target = js.get("failed_target")
        les.correct_location = js.get("correct_location")
        les.general_rule = str(js.get("general_rule", ""))[:400]
        les.confidence = str(js.get("confidence", "low"))
        les.parse_ok = True
    else:  # fall back to the raw observation only (no inference)
        les.observed = r["message"]
    return les


def load_lessons() -> list[Lesson]:
    if not LESSONS_PATH.exists():
        return []
    return [Lesson(**json.loads(l)) for l in open(LESSONS_PATH)]


def save_lesson(les: Lesson) -> None:
    with open(LESSONS_PATH, "a") as f:
        f.write(json.dumps(asdict(les)) + "\n")


def norm_loc(loc: str | None) -> str | None:
    if not loc:
        return None
    t = object_type(str(loc).strip()) or ""
    return t.replace(" ", "").lower() or None


def ground_lessons(corpus: Corpus, lessons: list[Lesson]) -> int:
    """Deterministic verification of the LLM's inference: keep `correct_location` only if the
    lesson's own window shows a successful PutObject to that type after the failure. Returns #dropped.
    Accepts the perceived type or the id's parent name, and normalises to the perceived type."""
    pos = {r["uid"]: i for i, r in enumerate(corpus.steps)}
    dropped = 0
    for les in lessons:
        if not les.correct_location:
            continue
        i = pos[les.source_uid]
        shown: dict[str, str] = {}  # accepted name -> perceived type (LLMs often use the parent's id name)
        for u in les.window_uids:
            r = corpus.steps[pos[u]]
            if pos[u] > i and r["action_type"] == "PutObject" and r["success"] and r["target_type"]:
                for name in (r["target_type"], object_type(r["target"])):
                    shown.setdefault(norm_loc(name), r["target_type"])
        hit = shown.get(norm_loc(les.correct_location))
        if hit:
            les.correct_location = hit
        else:
            les.correct_location = None
            dropped += 1
    return dropped


class SemanticRetriever:
    """Lesson-level retrieval with consolidation support, projected onto source steps."""

    name = "semantic"

    def __init__(self, corpus: Corpus, support_weight: float = 0.1, mode: str = "dense", ground: bool = True):
        self.lessons = load_lessons()
        if not self.lessons:
            raise FileNotFoundError(f"{LESSONS_PATH} missing: run scripts/build_lessons.py first")
        self.n_ungrounded = ground_lessons(corpus, self.lessons) if ground else 0
        self.uid_to_step = {r["uid"]: i for i, r in enumerate(corpus.steps)}
        self.src = np.array([self.uid_to_step[l.source_uid] for l in self.lessons])
        self.loc = [norm_loc(l.correct_location) for l in self.lessons]
        self.support_weight = support_weight
        texts = [l.text() for l in self.lessons]
        self.mode = mode
        if mode == "dense":  # fails loudly if the embedding server is unavailable
            from hem.llm.client import LLMClient

            self.cli = LLMClient()
            E = self.cli.embed(texts)
            self.E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        elif mode == "lexical":
            from hem.retrieval.retrievers import tokenize

            self.toks = [set(tokenize(t)) for t in texts]
        else:
            raise ValueError(mode)

    def _lesson_scores(self, q) -> np.ndarray:
        if self.mode == "dense":
            qv = self.cli.embed([q.text()], is_query=True)[0]
            return self.E @ (qv / (np.linalg.norm(qv) + 1e-9))
        from hem.retrieval.retrievers import tokenize

        qt = set(tokenize(q.instruction))
        return np.array([len(qt & t) / (len(t) ** 0.5 + 1e-9) for t in self.toks], dtype=np.float32)

    def score(self, q, idx: np.ndarray) -> np.ndarray:
        in_mem = np.isin(self.src, idx)
        ls = self._lesson_scores(q)
        # level-2 consolidation within this memory: support of each lesson's correct_location
        support: dict[str, int] = {}
        for j in np.flatnonzero(in_mem):
            if self.loc[j]:
                support[self.loc[j]] = support.get(self.loc[j], 0) + 1
        boost = np.array([np.log1p(support.get(self.loc[j], 0)) if self.loc[j] else 0.0 for j in range(len(ls))])
        ls = ls + self.support_weight * boost
        pos = {s: p for p, s in enumerate(idx)}
        out = np.full(len(idx), ls.min() - 1.0 if len(ls) else 0.0, dtype=np.float32)
        for j in np.flatnonzero(in_mem):
            p = pos[self.src[j]]
            out[p] = max(out[p], ls[j])
        return out

    def top_lessons(self, q, idx: np.ndarray, k: int = 5) -> list[Lesson]:
        in_mem = np.flatnonzero(np.isin(self.src, idx))
        if len(in_mem) == 0:
            return []
        ls = self._lesson_scores(q)[in_mem]
        return [self.lessons[in_mem[j]] for j in np.argsort(-ls)[:k]]
