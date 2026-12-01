"""Post hoc (2026-11-30): analysis of the evidence-position and dilution-budget controls (9B, L3 test).

Usage: uv run python scripts/posthoc_position_dilution.py
Reads experiments/results/generation_test_position_dilution.jsonl. Reports success under the paper's proxy and
under symbolic execution, paired differences (bootstrap 95% CI, exact McNemar) with one Holm correction over the
comparisons listed in COMPARISONS x two scorings. No LLM calls.
"""
from __future__ import annotations

import json
import re
from math import comb

import numpy as np

from hem.evaluation.symbolic_exec import Scene, execute
from hem.memory.store import ROOT

CONDS = ["no_memory", "oracle", "diluted_10", "diluted_20", "oracle_diluted", "diluted_80",
         "diluted_gold_first", "diluted_gold_last"]
COMPARISONS = [("diluted_gold_first", "oracle_diluted"), ("diluted_gold_last", "oracle_diluted"),
               ("diluted_gold_first", "diluted_gold_last"), ("oracle", "diluted_20"),
               ("diluted_20", "oracle_diluted"), ("oracle_diluted", "diluted_80")]
TASK_RE = re.compile(r"(?:Hide|store) (?:the|this) (\w+)")


def mcnemar(a, b) -> float:
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n = n10 + n01
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(n10, n01) + 1)) / 2 ** n)


def main():
    rows = [json.loads(l) for l in open(ROOT / "experiments/results/generation_test_position_dilution.jsonl")]
    objects = json.load(open(ROOT / "data/processed/object_types.json"))
    probes = {json.loads(l)["episode_id"]: json.loads(l) for l in open(ROOT / "data/processed/probes.jsonl")}
    gold = {json.loads(l)["episode_id"]: json.loads(l) for l in open(ROOT / "data/eval/gold.jsonl")}
    S: dict[str, dict[str, dict[str, float]]] = {"proxy": {}, "executed": {}}
    for r in rows:
        p, g = probes[r["episode_id"]], gold[r["episode_id"]]
        res = execute(r["plan"], Scene(objects.get(p["scene"], {})), TASK_RE.search(p["instruction"]).group(1),
                      r["family"], locked=g.get("locked_object"), preferred=g.get("preferred_target"))
        S["proxy"].setdefault(r["system"], {})[r["episode_id"]] = float(r["success"] > 0)
        S["executed"].setdefault(r["system"], {})[r["episode_id"]] = float(res.success)
    eps = sorted(S["proxy"]["oracle"])
    rng = np.random.default_rng(0)
    out = {"n": len(eps), "means": {}, "comparisons": []}
    for sc in S:
        out["means"][sc] = {c: float(np.mean([S[sc][c][e] for e in eps])) for c in CONDS}
    tests = []
    for sc in S:
        for a, b in COMPARISONS:
            x = np.array([S[sc][a][e] for e in eps])
            y = np.array([S[sc][b][e] for e in eps])
            d = x - y
            boot = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            tests.append({"scoring": sc, "a": a, "b": b, "diff": float(d.mean()),
                          "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                          "p": mcnemar(x, y)})
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p"])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(tests) - rank) * tests[i]["p"]))
        tests[i]["p_holm"] = running
    out["comparisons"] = tests
    print(f"L3 test, n={len(eps)}")
    for sc in S:
        print(f"  {sc:9s} " + "  ".join(f"{c} {out['means'][sc][c]:.2f}" for c in CONDS))
    for t in tests:
        print(f"  {t['scoring']:9s} {t['a']} - {t['b']}: {t['diff']:+.3f} [{t['ci'][0]:+.2f}, {t['ci'][1]:+.2f}] "
              f"p={t['p']:.3g} p_holm={t['p_holm']:.3g}")
    json.dump(out, open(ROOT / "experiments/results/posthoc_position_dilution.json", "w"), indent=1)


if __name__ == "__main__":
    main()
