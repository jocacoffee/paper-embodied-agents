"""Score the blind human annotation.

Usage: uv run python scripts/score_annotation.py [--split test]
Reports (1) agreement between the offline success proxy and the human judgement (accuracy, Cohen's
kappa, confusion), (2) explanation faithfulness and hallucination rate per system and family with
bootstrap 95% CIs. Single annotator = the author: no inter-annotator agreement (state as limitation).
Writes experiments/annotation/<split>/scores.json.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from hem.evaluation.metrics import bootstrap_ci
from hem.memory.store import ROOT


def kappa(a: list[int], b: list[int]) -> float:
    a, b = np.array(a), np.array(b)
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    d = ROOT / f"experiments/annotation/{a.split}"
    key = json.load(open(d / "key.json"))
    labels = {}
    for l in open(d / "labels.jsonl"):
        r = json.loads(l)
        labels[r["id"]] = r
    rows = [{**key[i], **labels[i]} for i in key if i in labels]
    print(f"{len(rows)}/{len(key)} items annotated")

    # 1) proxy validity (items judged 'incerto' are excluded and counted)
    sure = [r for r in rows if r["success"] in ("sim", "não")]
    h = [int(r["success"] == "sim") for r in sure]
    p = [int(float(key[r["id"]]["success"] or 0) > 0) for r in sure]
    out = {"n": len(rows), "n_uncertain": len(rows) - len(sure)}
    if sure:
        acc = float(np.mean(np.array(h) == np.array(p)))
        conf = {f"proxy{pp}_human{hh}": int(sum(1 for x, y in zip(p, h) if x == pp and y == hh))
                for pp in (0, 1) for hh in (0, 1)}
        out["proxy_agreement"] = {"accuracy": acc, "kappa": kappa(h, p), "confusion": conf}
        print(f"\nproxy vs human success: acc {acc:.3f}  kappa {kappa(h, p):.3f}  {conf}  "
              f"(uncertain excluded: {out['n_uncertain']})")
        for fam in sorted({r["family"] for r in sure}):
            s = [(x, y) for x, y, r in zip(p, h, sure) if r["family"] == fam]
            print(f"  {fam:28s} acc {np.mean([x == y for x, y in s]):.3f}  n={len(s)}")

    # 2) explanation quality per system
    fmap = {"sim": 1.0, "parcial": 0.5, "não / nada citado": 0.0}
    by = defaultdict(list)
    for r in rows:
        by[r["system"]].append(r)
    out["per_system"] = {}
    print(f"\n{'system':16s}{'n':>4s}{'faithful(sim)':>22s}{'faithful(score)':>22s}{'hallucination':>22s}")
    for sysn in sorted(by):
        rs = by[sysn]
        f1 = np.array([float(r["faithful"] == "sim") for r in rs])
        fs = np.array([fmap.get(r["faithful"], 0.0) for r in rs])
        hl = np.array([float(r["halluc"] == "sim") for r in rs])
        cells = {}
        line = f"{sysn:16s}{len(rs):>4d}"
        for name, v in (("faithful_yes", f1), ("faithful_score", fs), ("hallucination", hl)):
            lo, hi = bootstrap_ci(v)
            cells[name] = {"mean": float(v.mean()), "ci": [float(lo), float(hi)]}
            line += f"{v.mean():>10.2f} [{lo:.2f},{hi:.2f}]"
        out["per_system"][sysn] = {"n": len(rs), **cells}
        print(line)
    json.dump(out, open(d / "scores.json", "w"), indent=1)
    print(f"\n-> {(d / 'scores.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
