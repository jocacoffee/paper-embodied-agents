"""Run the retrieval-only experiment: every system x memory size x seed over one split.

Usage: uv run python scripts/run_retrieval.py [--split dev|test] [--config configs/retrieval.yaml]
Writes experiments/results/retrieval_<split>_per_query.jsonl and prints a summary table.
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from hem.evaluation.metrics import bootstrap_ci, query_metrics
from hem.memory.store import ROOT, Corpus, lifelong_memory
from hem.retrieval.registry import build, components_needed, fuse
from hem.retrieval.retrievers import Query


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/retrieval.yaml"))
    ap.add_argument("--split", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    split_name = args.split or cfg["split"]

    t0 = time.time()
    corpus = Corpus.load()
    needed = components_needed(cfg["systems"])
    comps = build(corpus, needed)
    print(f"index built in {time.time() - t0:.1f}s over {len(corpus.steps)} steps")

    gold = {json.loads(l)["episode_id"]: json.loads(l) for l in open(ROOT / "data/eval/gold.jsonl")}
    probes = {json.loads(l)["episode_id"]: json.loads(l) for l in open(ROOT / "data/processed/probes.jsonl")}
    targets = json.load(open(ROOT / "data/manifests/split.json"))[split_name]
    uid = np.array([r["uid"] for r in corpus.steps])

    out_path = ROOT / f"experiments/results/retrieval_{split_name}_per_query.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    lat = defaultdict(list)
    for K in cfg["memory_sizes"]:
        for seed in cfg["seeds"]:
            for e in targets:
                p = probes[e]
                q = Query(p["instruction"], p["scene"])
                idx = lifelong_memory(corpus, e, p["scene"], K, seed, gold)
                gmask = np.isin(uid[idx], gold[e]["evidence_uids"])
                tb = np.random.default_rng([seed, zlib.crc32(e.encode())]).permutation(len(idx))  # reproducible
                cache = {}
                for c in needed:
                    t = time.perf_counter()
                    cache[c] = comps[c].score(q, idx)
                    lat[c].append(time.perf_counter() - t)
                for sys_name, cs in cfg["systems"].items():
                    s = fuse(cs, cache, cfg["rrf_k"], tb)
                    m = query_metrics(np.asarray(s, dtype=np.float64), gmask, tiebreak=tb)
                    rows.append({"episode_id": e, "family": gold[e]["family"], "K": K, "seed": seed,
                                 "mem_steps": int(len(idx)), "system": sys_name, **m})
        print(f"K={K} done ({time.time() - t0:.0f}s)")
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # ---- summary: mean over seeds per query, then mean + 95% bootstrap CI over queries
    print(f"\nsplit={split_name}  n_queries={len(targets)}  -> {out_path.relative_to(ROOT)}")
    for metric in ("Hit@5", "MRR"):
        for fam in ("interaction_experience", "experience_generalization"):
            print(f"\n== {metric} | {fam}")
            print(f"{'system':32s}" + "".join(f"{'K=' + str(k):>18s}" for k in cfg["memory_sizes"]))
            for sys_name in cfg["systems"]:
                line = f"{sys_name:32s}"
                for K in cfg["memory_sizes"]:
                    per_q = defaultdict(list)
                    for r in rows:
                        if r["system"] == sys_name and r["K"] == K and r["family"] == fam:
                            per_q[r["episode_id"]].append(r[metric])
                    v = np.array([np.mean(x) for x in per_q.values()])
                    lo, hi = bootstrap_ci(v)
                    line += f"{v.mean():>8.3f} [{lo:.2f},{hi:.2f}]"
                print(line)
    print("\nmean component latency (ms/query):", {c: round(1000 * np.mean(v), 2) for c, v in lat.items()})


if __name__ == "__main__":
    main()
