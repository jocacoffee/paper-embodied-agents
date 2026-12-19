"""Evidence-grounded plan + explanation generation from retrieved memory.

Fairness: every system gets the same context budget (MAX_LINES memory lines). Retrieved steps are
expanded with their temporal neighbours (same episode) and shown chronologically, labelled [m1..mN]
so the LLM can cite them; citations are mapped back to step uids for evaluation.

Object aliases (`aliases=True`): long simulator ids that differ in one coordinate confused the 9B planner
on dev (2026-11-26). Objects of the current scene are shown as short typed handles (Drawer_1, Cabinet_2, ...) in the object
list, memories and lessons; ids from other scenes are shown by type only (they are not reachable here).
Plan targets are mapped back to simulator ids before scoring. Same rendering for every system.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from hem.ingestion.ingest import object_type
from hem.memory.store import Corpus

MAX_LINES = 40
NEIGHBOURS = (2, 3)  # steps before/after each retrieved step (L3 corrections land 3 steps after the failure)
OPENABLE = {"Cabinet", "Drawer", "Fridge", "Safe", "Microwave", "Box", "Dresser", "Toilet", "ShowerDoor", "Laptop"}

SYSTEM = (
    "You are the task planner of a household robot with a long-term memory. Plan the robot's next task "
    "using the memories provided. Memories are past observations of THIS robot; lessons are inferred from "
    "them. Ground your decisions in the memories, cite the memory ids you relied on, and do not claim "
    "anything the memories do not support. If memory is irrelevant, say so and plan from common sense. "
    "Answer with a single JSON object."
)

USER_TMPL = """Task: {instruction}
Current scene: {scene}
Objects known in this scene from previous visits: {objects}

Relevant memories (chronological):
{memories}
{lessons}
Return JSON with keys:
"plan": list of steps {{"action": one of Navigate|PickUp|Open|Close|PutObject, "target": {target_hint}}}; for PutObject the target is the receptacle the held object is put into/onto,
"explanation": 1-3 sentences explaining why this plan, referring to past experiences,
"evidence": list of memory ids (e.g. "m3") that support the plan (empty if none)."""


@dataclass
class Context:
    lines: list[str]
    line_uids: list[str]
    lessons: list[str] = field(default_factory=list)
    lesson_sources: list[str] = field(default_factory=list)
    line_scenes: list[str] = field(default_factory=list)
    lesson_scenes: list[str] = field(default_factory=list)


def build_context(corpus: Corpus, idx: np.ndarray, scores: np.ndarray | None, lessons=None,
                  max_lines: int = MAX_LINES, neighbours=NEIGHBOURS, only_positive: bool = False) -> Context:
    """Top-ranked steps + temporal neighbours, until the line budget is used; chronological output.

    only_positive: use only items with score > 0 (oracle: gold evidence, no filler).
    """
    before, after = (neighbours, neighbours) if isinstance(neighbours, int) else neighbours
    chosen: set[int] = set()
    if scores is not None:
        pos_of = {int(s): p for p, s in enumerate(idx)}
        for p in np.argsort(-scores, kind="stable"):
            if only_positive and scores[p] <= 0:
                break
            i = int(idx[p])
            a, b = corpus.ep_ranges[corpus.steps[i]["episode_id"]]
            for j in range(max(a, i - before), min(b, i + after + 1)):
                if j in pos_of and len(chosen) < max_lines:
                    chosen.add(j)
            if len(chosen) >= max_lines:
                break
    # chronological = order of appearance in the lifelong timeline `idx`
    rank_in_time = {int(s): p for p, s in enumerate(idx)}
    order = sorted(chosen, key=lambda j: rank_in_time[j])
    ctx = Context(lines=[corpus.texts[j] for j in order], line_uids=[corpus.steps[j]["uid"] for j in order],
                  line_scenes=[corpus.steps[j]["scene"] for j in order])
    for les in lessons or []:
        ctx.lessons.append(les.text())
        ctx.lesson_sources.append(les.source_uid)
        ctx.lesson_scenes.append(les.scene)
    return ctx


def place_block(ctx: Context, in_block: list[bool], where: str) -> Context:
    """Post hoc (2026-11-30): move the lines flagged `in_block` (the target episode's lines) to the start
    or the end of the context as one block, keeping the order inside the block and among the other lines.
    The set of lines is unchanged; only their position in the prompt moves."""
    if where not in ("first", "last"):
        raise ValueError(f"gold_position must be 'first' or 'last', got {where!r}")
    idx = list(range(len(ctx.lines)))
    block = [i for i in idx if in_block[i]]
    rest = [i for i in idx if not in_block[i]]
    order = block + rest if where == "first" else rest + block
    return Context(lines=[ctx.lines[i] for i in order], line_uids=[ctx.line_uids[i] for i in order],
                   lessons=ctx.lessons, lesson_sources=ctx.lesson_sources,
                   line_scenes=[ctx.line_scenes[i] for i in order], lesson_scenes=ctx.lesson_scenes)


PARAPHRASE = [("Task: ", "Your task: "), ("Current scene: ", "You are now in: "),
              ("Objects known in this scene from previous visits: ", "Objects you know here from earlier visits: "),
              ("Relevant memories (chronological):", "Memories relevant to the task (in time order):"),
              ("Return JSON with keys:", "Answer in JSON with these keys:")]


def paraphrase_prompt(prompt: str) -> str:
    """Post hoc (2026-12-19, review): same information and no added memory, only the field labels of the user
    prompt reworded. Measures how much success changes under any prompt change."""
    for old, new in PARAPHRASE:
        if prompt.count(old) != 1:
            raise ValueError(f"expected exactly one {old!r} in the prompt")
        prompt = prompt.replace(old, new)
    return prompt


def own_household_scores(scores: np.ndarray, is_gold: np.ndarray, own: np.ndarray) -> np.ndarray:
    """Post hoc (2026-12-19, review): keep the ranking but allow only steps of the target household, gold first.
    Steps of other households get 0, so build_context(only_positive=True) never selects them."""
    s = scores - scores.min() + 1e-3
    return np.where(own, s + is_gold * 2 * (s.max() + 1.0), 0.0)


def scene_object_ids(corpus: Corpus, idx: np.ndarray, scene: str, limit: int = 60) -> list[str]:
    """Receptacle-like object ids perceived in `scene` during earlier visits (permitted input).
    Identical for every system (it is the robot's map, not retrieved memory)."""
    keep = OPENABLE | {"Drawer", "Shelf", "CounterTop", "SideTable", "DiningTable", "Desk", "Dresser", "SinkBasin",
                       "ShelvingUnit", "TVStand", "CoffeeTable", "BathtubBasin", "GarbageCan", "Sofa", "Bed"}
    seen: dict[str, None] = {}
    for i in idx:
        r = corpus.steps[int(i)]
        if r["scene"] == scene:
            for o in [r["target"], *r["visible"]]:
                if o and corpus.type_of(scene, o) in keep:
                    seen.setdefault(o, None)
    return list(seen)[:limit]


ID_RE = re.compile(r"<?\b[A-Za-z]+\|[^\s>,;)]+>?")


class Aliases:
    """Current-scene object id <-> short typed handle (Drawer_1, Cabinet_2, ...)."""

    def __init__(self, corpus: Corpus, scene: str, ids: list[str]):
        self.corpus, self.scene = corpus, scene
        self.to_alias: dict[str, str] = {}
        self.to_id: dict[str, str] = {}
        self.counts: dict[str, int] = {}
        for o in ids:
            self.add(o)

    def add(self, o: str) -> str:
        """Handle = perceived type + per-type counter (Drawer_3): short, and the type cannot be lost
        (dev v2: with bare O-numbers the planner attributed the wrong type to a handle)."""
        if o not in self.to_alias:
            t = (self.corpus.type_of(self.scene, o) or object_type(o) or "Object").replace(" ", "")
            self.counts[t] = self.counts.get(t, 0) + 1
            a = f"{t}_{self.counts[t]}"
            self.to_alias[o], self.to_id[a.lower()] = a, o
        return self.to_alias[o]

    def label(self, o: str) -> str:
        return self.add(o)

    def rewrite(self, text: str, scene: str) -> str:
        def sub(m):
            raw = m.group(0)
            o = raw.strip("<>")
            if scene == self.scene:
                a = self.add(o)
                return f"<{a}>" if raw.startswith("<") else a
            return "" if raw.startswith("<") else (self.corpus.type_of(scene, o) or o)
        return re.sub(r"\s{2,}", " ", ID_RE.sub(sub, text))

    def resolve(self, target):
        t = str(target or "").strip().strip("<>")
        return self.to_id.get(t.lower(), t)


def alias_context(ctx: Context, al: Aliases) -> Context:
    return Context(lines=[al.rewrite(t, sc) for t, sc in zip(ctx.lines, ctx.line_scenes)],
                   line_uids=ctx.line_uids,
                   lessons=[al.rewrite(t, sc) for t, sc in zip(ctx.lessons, ctx.lesson_scenes)],
                   lesson_sources=ctx.lesson_sources, line_scenes=ctx.line_scenes, lesson_scenes=ctx.lesson_scenes)


def resolve_plan(plan, al: Aliases):
    if not isinstance(plan, list):
        return plan
    return [{**s, "target": al.resolve(s.get("target"))} if isinstance(s, dict) else s for s in plan]


def scene_objects(corpus: Corpus, idx: np.ndarray, scene: str, limit: int = 60) -> list[str]:
    """Object ids perceived in `scene` during earlier visits (oracle perception, permitted input).
    Identical for every system (it is the robot's map, not retrieved memory)."""
    keep = OPENABLE | {"Drawer", "Shelf", "CounterTop", "SideTable", "DiningTable", "Desk", "Dresser", "SinkBasin",
                       "ShelvingUnit", "TVStand", "CoffeeTable", "BathtubBasin", "GarbageCan", "Sofa", "Bed"}
    seen: dict[str, None] = {}
    for i in idx:
        r = corpus.steps[int(i)]
        if r["scene"] == scene:
            for o in [r["target"], *r["visible"]]:
                t = corpus.type_of(scene, o)
                if o and t in keep:
                    seen.setdefault(f"{o} ({t})" if t != object_type(o) else o, None)
    return list(seen)[:limit]


def render_prompt(instruction: str, scene: str, objects: list[str], ctx: Context, aliases: bool = False) -> str:
    mem = "\n".join(f"[m{n + 1}] {t}" for n, t in enumerate(ctx.lines)) or "(no memories)"
    les = ""
    if ctx.lessons:
        les = "\nLessons inferred from past failures:\n" + "\n".join(
            f"[l{n + 1}] {t}" for n, t in enumerate(ctx.lessons)) + "\n"
    return USER_TMPL.format(instruction=instruction, scene=scene,
                            objects=", ".join(objects) if objects else "none (never visited)",
                            memories=mem, lessons=les,
                            target_hint=("object handle (e.g. Cabinet_2) if known, else object type" if aliases
                                         else "object id if known, else object type"))


def cited_uids(evidence: list, ctx: Context) -> list[str]:
    out = []
    for e in evidence or []:
        e = str(e).strip().lower().strip("[]")
        if e.startswith("m") and e[1:].isdigit() and 0 < int(e[1:]) <= len(ctx.line_uids):
            out.append(ctx.line_uids[int(e[1:]) - 1])
        elif e.startswith("l") and e[1:].isdigit() and 0 < int(e[1:]) <= len(ctx.lesson_sources):
            out.append(ctx.lesson_sources[int(e[1:]) - 1])
    return out
