"""Post hoc (2026-12-19): controls asked for in the workshop review (9B, L3 test). No LLM calls.

Usage: uv run python scripts/posthoc_review_controls.py
W1 use and retrieval gap at 10/20/40/80 lines; W2 success under a reworded prompt without memory;
W3 filler from the target household only, against the pooled store at matched gold position.
Proxy and executed scoring; paired bootstrap 95% CI, exact McNemar, Holm within each scoring.
All conditions ran on LM Studio MLX engine 1.11.0. The first run of diluted_10/20/80 and diluted_gold_first/last
(2026-11-30, generation_test_position_dilution.jsonl) used 1.15.2; engine_check() compares the two runs.
"""
from __future__ import annotations

import json

import numpy as np
from posthoc_position_dilution import TASK_RE, mcnemar

from hem.evaluation.symbolic_exec import Scene, execute
from hem.memory.store import ROOT

FILES = ["placebo", "position_dilution_mlx111", "review_controls"]
BUDGET = {10: ("diluted_10", "hybrid_10"), 20: ("diluted_20", "hybrid_20"), 40: ("oracle_diluted", "hybrid"),
          80: ("diluted_80", "hybrid_80")}
COMPARISONS = [p for d, h in BUDGET.values() for p in (("oracle", d), (d, h))] + [
    ("no_memory_paraphrase", "no_memory"), ("diluted_own", "oracle_diluted"), ("diluted_own", "diluted_gold_first"),
    ("oracle", "diluted_own"), ("diluted_gold_first", "oracle_diluted"), ("diluted_gold_last", "oracle_diluted"),
    ("diluted_gold_first", "diluted_gold_last"), ("diluted_20", "oracle_diluted"), ("oracle_diluted", "diluted_80")]


def load():
    objects = json.load(open(ROOT / "data/processed/object_types.json"))
    probes = {r["episode_id"]: r for r in map(json.loads, open(ROOT / "data/processed/probes.jsonl"))}
    gold = {r["episode_id"]: r for r in map(json.loads, open(ROOT / "data/eval/gold.jsonl"))}
    S = {"proxy": {}, "executed": {}}
    for tag in FILES:
        for r in map(json.loads, open(ROOT / f"experiments/results/generation_test_{tag}.jsonl")):
            e = r["episode_id"]
            res = execute(r["plan"], Scene(objects.get(probes[e]["scene"], {})),
                          TASK_RE.search(probes[e]["instruction"]).group(1), r["family"],
                          locked=gold[e].get("locked_object"), preferred=gold[e].get("preferred_target"))
            for sc, v in (("proxy", r["success"] > 0), ("executed", res.success)):
                old = S[sc].setdefault(r["system"], {}).setdefault(e, float(v))
                assert old == float(v), f"{r['system']} {e}: cached condition differs between result files"
    return S


def engine_check():
    """Same prompts, same model, two engine versions: how often replies and success differ."""
    old, new = ({(r["system"], r["episode_id"]): r for r in map(json.loads, open(
        ROOT / f"experiments/results/generation_test_{t}.jsonl"))} for t in ("position_dilution", "position_dilution_mlx111"))
    res = {}
    for c in sorted({k[0] for k in new}):
        pairs = [(old[k], v) for k, v in new.items() if k[0] == c]
        res[c] = {"same_reply": float(np.mean([a["reply"] == b["reply"] for a, b in pairs])),
                  "same_success": float(np.mean([(a["success"] > 0) == (b["success"] > 0) for a, b in pairs])),
                  "success_1.15.2": float(np.mean([a["success"] > 0 for a, _ in pairs])),
                  "success_1.11.0": float(np.mean([b["success"] > 0 for _, b in pairs]))}
        print(f"  engine {c}: {res[c]}")
    return res


def main():
    S = load()
    eps = sorted(S["proxy"]["oracle"])
    rng = np.random.default_rng(0)
    out = {"n": len(eps), "means": {}, "comparisons": [], "flips": {}, "engine": engine_check()}
    for sc, conds in S.items():
        assert all(sorted(v) == eps for v in conds.values())
        X = {c: np.array([v[e] for e in eps]) for c, v in conds.items()}
        out["means"][sc] = {c: float(x.mean()) for c, x in X.items()}
        print(f"\n{sc}: " + "  ".join(f"{c} {x.mean():.3f}" for c, x in X.items()))
        tests = []
        for a, b in COMPARISONS:
            d = X[a] - X[b]
            boot = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            tests.append({"scoring": sc, "a": a, "b": b, "diff": float(d.mean()), "won": int((d > 0).sum()),
                          "lost": int((d < 0).sum()), "ci": [float(q) for q in np.percentile(boot, [2.5, 97.5])],
                          "p": mcnemar(X[a], X[b])})
        running = 0.0
        for rank, t in enumerate(sorted(tests, key=lambda t: t["p"])):
            running = max(running, min(1.0, (len(tests) - rank) * t["p"]))
            t["p_holm"] = running
        for t in tests:
            print(f"  {t['a']} - {t['b']}: {t['diff']:+.3f} [{t['ci'][0]:+.2f}, {t['ci'][1]:+.2f}] "
                  f"{t['won']}/{t['lost']} p={t['p']:.3g} p_holm={t['p_holm']:.3g}")
        out["comparisons"] += tests
        prior = X["no_memory"] == 1
        out["flips"][sc] = {c: {"prior_correct_n": int(prior.sum()), "kept": float(X[c][prior].mean()),
                                "lost": int((prior & (X[c] == 0)).sum()), "gained": int((~prior & (X[c] == 1)).sum()),
                                "gate": float(np.maximum(X["no_memory"], X[c]).mean())}
                            for c in ("no_memory_paraphrase", "random", "hybrid", "oracle_diluted", "diluted_own")}
        for c, v in out["flips"][sc].items():
            print(f"  prior-correct under {c}: {v}")
    json.dump(out, open(ROOT / "experiments/results/posthoc_review_controls.json", "w"), indent=1)


if __name__ == "__main__":
    main()
