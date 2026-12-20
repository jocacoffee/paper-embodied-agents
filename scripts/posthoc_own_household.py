"""Post hoc (2026-12-19): confounds of diluted_own (filler only from the target household). No LLM calls.

Usage: uv run python scripts/run_generation.py --config configs/generation_review_controls.yaml --split test \
           --emit-requests /tmp/rc.jsonl
       uv run python scripts/posthoc_own_household.py /tmp/rc.jsonl
Compares context length, number of corrections and extra placements on the preferred type outside the gold block,
and success on the probes where neither filler holds such an extra placement.
"""
from __future__ import annotations

import collections
import json
import re
import statistics as st
import sys

from hem.memory.store import ROOT

CONDS = ("oracle", "diluted_own", "oracle_diluted")


def main(path: str) -> None:
    lines = collections.defaultdict(dict)
    for r in map(json.loads, open(path)):
        lines[r["tag"].split(":")[-1]][r["episode_id"]] = re.findall(r"^\[m\d+\] (.*)$", r["user"], re.M)
    gold = {r["episode_id"]: r for r in map(json.loads, open(ROOT / "data/eval/gold.jsonl"))}
    ok = collections.defaultdict(dict)
    for r in map(json.loads, open(ROOT / "experiments/results/generation_test_review_controls.jsonl")):
        ok[r["system"]][r["episode_id"]] = r["success"] > 0

    def extra(cond, e):
        block = set(lines["oracle"][e])
        pat = re.compile(rf"PutObject {gold[e]['preferred_target']}\b.*-> OK")
        return any(pat.search(x) for x in lines[cond][e] if x not in block)

    for c in CONDS:
        n = [len(v) for v in lines[c].values()]
        corr = st.mean(sum("HumanIntervention" in x for x in v) for v in lines[c].values())
        print(f"{c}: lines {min(n)}-{max(n)}, corrections {corr:.2f}, probes with an extra gold-type placement "
              f"{sum(extra(c, e) for e in lines[c])}")
    keep = [e for e in lines["oracle"] if not extra("diluted_own", e) and not extra("oracle_diluted", e)]
    print(f"no extra placement in either filler: n={len(keep)}",
          {c: round(st.mean(ok[c][e] for e in keep), 3) for c in CONDS})


if __name__ == "__main__":
    main(sys.argv[1])
