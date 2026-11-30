"""Post hoc (2026-11-30): symbolic execution of every saved test plan vs the offline proxy.

Usage: uv run python scripts/run_symbolic_exec.py
Writes experiments/results/symbolic_exec_test.json and prints, per results file, family and system:
proxy success, executed success (lenient and strict = Navigate required before acting), and the main
failure reasons of plans the proxy counted as successes. No LLM calls.
"""
from __future__ import annotations

import collections
import json
import re

from hem.evaluation.symbolic_exec import Scene, execute
from hem.memory.store import ROOT

FILES = {
    "qwen3.5-9b": ["generation_test.jsonl", "generation_test_placebo.jsonl"],
    "qwen3-14b": ["generation_test_qwen3-14b-random.jsonl"],
    "ministral3-8b": ["generation_test_ministral3-8b.jsonl"],
    "sonnet55_off": ["generation_test_sonnet55_off.jsonl"],
    "sonnet55_on": ["generation_test_sonnet55_on.jsonl"],
    "gemini31pro": ["generation_test_gemini31pro.jsonl"],
}
TASK_RE = re.compile(r"(?:Hide|store) (?:the|this) (\w+)")


def main():
    objects = json.load(open(ROOT / "data/processed/object_types.json"))
    probes = {json.loads(l)["episode_id"]: json.loads(l) for l in open(ROOT / "data/processed/probes.jsonl")}
    gold = {json.loads(l)["episode_id"]: json.loads(l) for l in open(ROOT / "data/eval/gold.jsonl")}
    scenes: dict[str, Scene] = {}
    out = {}
    for planner, files in FILES.items():
        seen = set()
        for f in files:
            for line in open(ROOT / "experiments/results" / f):
                r = json.loads(line)
                key = (r["episode_id"], r["system"])
                if key in seen:  # placebo file repeats the shared conditions
                    continue
                seen.add(key)
                p, g = probes[r["episode_id"]], gold[r["episode_id"]]
                sc = scenes.setdefault(p["scene"], Scene(objects.get(p["scene"], {})))
                task = TASK_RE.search(p["instruction"]).group(1)
                kw = dict(locked=g.get("locked_object"), preferred=g.get("preferred_target"))
                lenient = execute(r["plan"], sc, task, r["family"], **kw)
                strict = execute(r["plan"], sc, task, r["family"], strict=True, **kw)
                cell = out.setdefault(planner, {}).setdefault(r["family"], {}).setdefault(
                    r["system"], {"n": 0, "proxy": 0, "exec": 0, "exec_strict": 0, "proxy_only": collections.Counter(),
                                  "items": {}})
                cell["n"] += 1
                cell["proxy"] += int(r["success"] > 0)
                cell["exec"] += int(lenient.success)
                cell["exec_strict"] += int(strict.success)
                if r["success"] > 0 and not lenient.success:
                    cell["proxy_only"][lenient.reason] += 1
                cell["items"][r["episode_id"]] = [int(r["success"] > 0), int(lenient.success), int(strict.success)]
    report = {}
    for planner, fams in out.items():
        print(f"\n== {planner}")
        for fam, systems in fams.items():
            print(f"  {fam}")
            for s, c in systems.items():
                n = c["n"]
                top = ", ".join(f"{k} {v}" for k, v in c["proxy_only"].most_common(3))
                print(f"    {s:16s} n={n:3d}  proxy {c['proxy'] / n:.2f}  exec {c['exec'] / n:.2f}  "
                      f"strict {c['exec_strict'] / n:.2f}  | proxy-only: {top}")
                report.setdefault(planner, {}).setdefault(fam, {})[s] = {
                    "n": n, "proxy": c["proxy"] / n, "exec": c["exec"] / n, "exec_strict": c["exec_strict"] / n,
                    "proxy_only_reasons": dict(c["proxy_only"]), "items": c["items"]}
    path = ROOT / "experiments/results/symbolic_exec_test.json"
    json.dump(report, open(path, "w"))
    print(f"\n-> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
