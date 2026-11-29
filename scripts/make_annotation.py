"""Build a BLIND human-annotation sample from generation results.

Usage: uv run python scripts/make_annotation.py [--split test] [--per-cell 6] [--seed 20261126]
  Samples `per-cell` rows per (family x system), shuffles them, hides the system name.
Writes experiments/annotation/<split>/items.json (what the annotator sees) and key.json (item -> system,
proxy metrics), kept apart so the annotator never sees which system produced a plan.

The annotator sees the evaluator-side rule (hidden from the agent): this is a human evaluation, the
rule is needed to judge task success, and nothing flows back into the system.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict

from hem.memory.store import ROOT


def scene_objects_shown(episode_ids, memory_size=-1, seed=0):
    """The perceived-object list exactly as the planner saw it (handle = simulator id). It is the same for
    every system, so it does not reveal which system produced a plan."""
    import numpy as np  # noqa: F401
    from hem.generation.planner import Aliases, scene_object_ids
    from hem.memory.store import Corpus, lifelong_memory
    corpus = Corpus.load()
    gold = {json.loads(l)["episode_id"]: json.loads(l) for l in open(ROOT / "data/eval/gold.jsonl")}
    probes = {json.loads(l)["episode_id"]: json.loads(l) for l in open(ROOT / "data/processed/probes.jsonl")}
    out = {}
    for e in set(episode_ids):
        sc = probes[e]["scene"]
        idx = lifelong_memory(corpus, e, sc, memory_size, seed, gold)
        ids = scene_object_ids(corpus, idx, sc)
        al = Aliases(corpus, sc, ids)
        out[e] = [f"{al.label(o)} = {o}" for o in ids]
    return out


MREF = __import__("re").compile(r"\b([ml])(\d+)(?:\s*(?:-|\u2013|to|through)\s*\1?(\d+))?\b", __import__("re").I)


def mentioned_lines(prompts_path, items, key):
    """Memory/lesson lines that an explanation names by id (m13, m13-m18, l2) but that the planner did not cite.
    Taken from the exact prompts the planner saw (run_generation.py --emit-requests; checked against the LLM
    cache: identical). Same rendering for every system, so the condition stays hidden; uncited lines only."""
    import re
    prompts = {}
    for l in open(prompts_path):
        r = json.loads(l)
        prompts[(r["episode_id"], r["tag"].split(":", 1)[1])] = r["user"]
    out = {}
    for it in items:
        k = key[it["id"]]
        user = prompts[(k["episode_id"], k["system"])]
        lines = {m.group(1).lower() + m.group(2): m.group(0) for m in re.finditer(r"(?m)^\[([ml])(\d+)\] .*$", user)}
        cited = {re.match(r"\[([ml]\d+)\]", c).group(1).lower() for c in it.get("cited_text", []) if c.startswith("[")}
        want = []
        for m in MREF.finditer(it.get("explanation") or ""):
            p, a, b = m.group(1).lower(), int(m.group(2)), m.group(3)
            for n in range(a, (int(b) if b else a) + 1):
                if f"{p}{n}" not in want and f"{p}{n}" not in cited:
                    want.append(f"{p}{n}")
        out[it["id"]] = [lines.get(w, f"[{w}] (not in the prompt)") for w in want]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--per-cell", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--exclude", nargs="*", default=[], help="systems to leave out")
    ap.add_argument("--prompts", default="", help="with --augment: jsonl from run_generation --emit-requests")
    ap.add_argument("--augment", action="store_true",
                    help="add the scene-object list to an existing sample in place (same items, labels kept)")
    a = ap.parse_args()

    if a.augment:
        d = ROOT / f"experiments/annotation/{a.split}"
        items, key = json.load(open(d / "items.json")), json.load(open(d / "key.json"))
        objs = scene_objects_shown([key[it["id"]]["episode_id"] for it in items])
        ment = mentioned_lines(a.prompts, items, key) if a.prompts else {}
        for it in items:
            it["scene_objects"] = objs[key[it["id"]]["episode_id"]]
            if a.prompts:
                it["mentioned_lines"] = ment[it["id"]]
        json.dump(items, open(d / "items.json", "w"), indent=1)
        print(f"added scene objects{' and mentioned lines' if a.prompts else ''} to {len(items)} items")
        return

    rows = [json.loads(l) for l in open(ROOT / f"experiments/results/generation_{a.split}.jsonl")]
    gold = {json.loads(l)["episode_id"]: json.loads(l) for l in open(ROOT / "data/eval/gold.jsonl")}
    probes = {json.loads(l)["episode_id"]: json.loads(l) for l in open(ROOT / "data/processed/probes.jsonl")}

    cells = defaultdict(list)
    for r in rows:
        if r["system"] not in a.exclude:
            cells[(r["family"], r["system"])].append(r)
    rng = random.Random(a.seed)
    sample = []
    for k in sorted(cells):
        rs = sorted(cells[k], key=lambda r: r["episode_id"])
        sample += rng.sample(rs, min(a.per_cell, len(rs)))
    rng.shuffle(sample)

    items, key = [], {}
    for n, r in enumerate(sample, 1):
        g, p = gold[r["episode_id"]], probes[r["episode_id"]]
        iid = f"a{n:03d}"
        if g["family"] == "interaction_experience":
            rule = f"{g['rule_text']}  [locked object: {g['locked_object']}]"
        else:
            rule = f"{g['rule_text']}  [preferred receptacle type: {g['preferred_target']}]"
        items.append({
            "id": iid, "family": g["family"], "instruction": p["instruction"], "scene": p["scene"],
            "hidden_rule": rule, "plan": r.get("plan"), "explanation": r.get("explanation"),
            "cited_text": r.get("cited_text"), "n_cited": r.get("n_cited", 0),
        })
    objs = scene_objects_shown([key_r["episode_id"] for key_r in sample])
    for it, r in zip(items, sample):
        it["scene_objects"] = objs[r["episode_id"]]
        key[iid] = {k: r.get(k) for k in ("episode_id", "system", "family", "success", "err", "evidence_hit",
                                           "parsed")}
    out = ROOT / f"experiments/annotation/{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(items, open(out / "items.json", "w"), indent=1)
    json.dump(key, open(out / "key.json", "w"), indent=1)
    print(f"{len(items)} items ({len(cells)} cells x <= {a.per_cell}) -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
