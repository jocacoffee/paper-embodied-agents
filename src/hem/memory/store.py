"""Memory store: canonical text rendering, dev/test split and lifelong (multi-episode) memory construction.

Lifelong setting (derived protocol, see docs/dataset_analysis.md §5):
  memory(target, K, seed) = steps of the target episode + steps of K distractor episodes,
  concatenated as one robot history in a seeded random episode order. Distractors come from the
  memory-only pool (passive_observation + dynamic_tracking) and must NOT visit the probe scene.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hem.ingestion.ingest import object_type

ROOT = Path(__file__).resolve().parents[3]
SPLIT_SEED = 20261125
N_DEV_PER_FAMILY = 15


def canonical_text(r: dict) -> str:
    """Render a step from structured fields only.

    The scripted `natural_language` field is NOT used: it begins with "Try…" in 100% of evidence
    steps and 0% of the others (benchmark artifact, dataset_analysis §5.2).
    """
    parts = [f"{r['action_type']} {r['target_type'] or ''}".strip()]
    if r["target"]:
        parts.append(f"<{r['target']}>")
    if r["holding"]:
        parts.append(f"holding {r.get('holding_type') or object_type(r['holding'])}")
    status = "OK" if r["success"] else "FAILED"
    return f"[{r['room_type']} {r['scene']}] {' '.join(parts)} -> {status}: {r['message']}"


def _load_types(root: Path) -> dict:
    f = root / "data/processed/object_types.json"
    if not f.exists():
        return {}
    return {(sc, oid): t for sc, d in json.load(open(f)).items() for oid, t in d.items()}


@dataclass
class Corpus:
    """All steps (targets + distractor pool), with per-episode index ranges."""

    steps: list[dict]
    texts: list[str]
    episode_ids: np.ndarray  # per step
    ep_ranges: dict[str, tuple[int, int]]  # episode_id -> [start, end)
    ep_scenes: dict[str, set[str]]
    targets: list[str]
    distractors: list[str]
    obj_types: dict = None  # (scene, object_id) -> perceived type

    def type_of(self, scene: str, obj_id: str | None) -> str | None:
        if not obj_id:
            return None
        return (self.obj_types or {}).get((scene, obj_id)) or object_type(obj_id)

    @classmethod
    def load(cls, root: Path = ROOT) -> "Corpus":
        steps: list[dict] = []
        targets, distractors = [], []
        for fname, bucket in (("memory_steps.jsonl", targets), ("distractor_steps.jsonl", distractors)):
            for line in open(root / "data/processed" / fname):
                r = json.loads(line)
                if not steps or steps[-1]["episode_id"] != r["episode_id"]:
                    bucket.append(r["episode_id"])
                steps.append(r)
        ranges: dict[str, list[int]] = {}
        scenes: dict[str, set[str]] = {}
        for i, r in enumerate(steps):
            e = r["episode_id"]
            ranges.setdefault(e, [i, i])[1] = i + 1
            scenes.setdefault(e, set()).add(r["scene"])
        return cls(
            steps=steps,
            texts=[canonical_text(r) for r in steps],
            episode_ids=np.array([r["episode_id"] for r in steps]),
            ep_ranges={k: (v[0], v[1]) for k, v in ranges.items()},
            ep_scenes=scenes,
            targets=targets,
            distractors=distractors,
            obj_types=_load_types(root),
        )


def dev_test_split(gold: dict[str, dict], seed: int = SPLIT_SEED) -> dict[str, list[str]]:
    """Seeded, family-stratified split. Dev is for design/debugging only; test is run once frozen."""
    rng = random.Random(seed)
    split = {"dev": [], "test": []}
    for fam in sorted({g["family"] for g in gold.values()}):
        ids = sorted(e for e, g in gold.items() if g["family"] == fam)
        dev = set(rng.sample(ids, N_DEV_PER_FAMILY))
        split["dev"] += [e for e in ids if e in dev]
        split["test"] += [e for e in ids if e not in dev]
    return split


def _signature(corpus: Corpus, e: str) -> dict:
    a, b = corpus.ep_ranges[e]
    st = corpus.steps[a:b]
    return {
        "opened_ok": {(r["scene"], r["target"]) for r in st if r["action_type"] == "Open" and r["success"]},
        "placed_types": {object_type(r["holding"]) for r in st if r["action_type"] == "PutObject" and r["holding"]},
    }


def compatible_pool(corpus: Corpus, target: str, probe_scene: str, gold: dict[str, dict]) -> list[str]:
    """Episodes that can share one consistent world history with `target`.

    Pool = memory-only distractors + all OTHER benchmark episodes (they carry real failures).
    Conflict rules (evaluator-side protocol construction, not agent input):
      L2 target: drop episodes that successfully Open the target's locked object in the probe scene
                 (object ids are only compared within the same scene: ProcTHOR ids repeat across houses).
      L3 target: drop episodes that place any object of the habit's types (contradicting habit),
                 and other L3 households whose habit covers the same object types.
    """
    g = gold[target]
    if not hasattr(corpus, "_sig"):
        corpus._sig = {e: _signature(corpus, e) for e in corpus.ep_ranges}
    pool = []
    for e in corpus.distractors + corpus.targets:
        if e == target:
            continue
        s = corpus._sig[e]
        if g["locked_object"] and (probe_scene, g["locked_object"]) in s["opened_ok"]:
            continue
        if g["rule_object_types"]:
            types = set(g["rule_object_types"])
            if types & s["placed_types"]:
                continue
            if e in gold and types & set(gold[e]["rule_object_types"]):
                continue
        pool.append(e)
    return pool


def lifelong_memory(
    corpus: Corpus, target: str, probe_scene: str, k: int, seed: int, gold: dict[str, dict]
) -> np.ndarray:
    """Return step indices (in chronological order) of the lifelong memory for one target.

    k = -1 means all compatible episodes.
    """
    compatible = compatible_pool(corpus, target, probe_scene, gold)
    rng = random.Random(f"{seed}:{target}")
    chosen = compatible if k < 0 else rng.sample(compatible, min(k, len(compatible)))
    order = chosen + [target]
    rng.shuffle(order)  # target lands at a seeded random position in the timeline
    return np.concatenate([np.arange(*corpus.ep_ranges[e]) for e in order])
