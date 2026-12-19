"""Downstream run: for each target and system, retrieve -> build context -> LLM plan -> offline metrics.

Usage: uv run python scripts/run_generation.py [--split dev|test] [--limit N] [--dry-run]
  --dry-run   build prompts and print one per system, no LLM calls (checks context + budget)
Writes experiments/results/generation_<split>.jsonl (one row per target x system, incl. raw reply).
"""
from __future__ import annotations

import argparse
import json
import re
import random
import time
import zlib
from collections import defaultdict

import numpy as np
import yaml

from hem.evaluation.metrics import bootstrap_ci
from hem.evaluation.task_metrics import evaluate
from hem.generation.planner import (MAX_LINES, SYSTEM, Aliases, alias_context, build_context, cited_uids, own_household_scores,
                                    paraphrase_prompt, place_block,
                                    render_prompt, resolve_plan, scene_object_ids, scene_objects)
from hem.memory.store import ROOT, Corpus, lifelong_memory
from hem.retrieval.registry import build, components_needed, fuse
from hem.retrieval.retrievers import Query


def pick_targets(split: list[str], gold: dict, n: int, seed: int) -> list[str]:
    if not n:
        return split
    rng = random.Random(seed)
    out = []
    for fam in sorted({gold[e]["family"] for e in split}):
        ids = sorted(e for e in split if gold[e]["family"] == fam)
        k = n.get(fam, 0) if isinstance(n, dict) else n  # int, or {family: n}; 0 = all of that family
        out += sorted(rng.sample(ids, min(k, len(ids)))) if k else ids
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/generation.yaml"))
    ap.add_argument("--split", default=None)
    ap.add_argument("--limit", type=int, default=0, help="first N targets only (smoke test)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--emit-requests", default="",
                    help="write the chat requests (system, user, max_tokens, tag) to this jsonl and exit, no LLM calls "
                         "(input for scripts/api_batch.py, which fills the cache; then rerun without this flag)")
    ap.add_argument("--rescore", action="store_true",
                    help="recompute metrics from the saved plans (no LLM calls), rewrite the results file")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    split_name = args.split or cfg["split"]

    corpus = Corpus.load()
    gold = {json.loads(l)["episode_id"]: json.loads(l) for l in open(ROOT / "data/eval/gold.jsonl")}
    probes = {json.loads(l)["episode_id"]: json.loads(l) for l in open(ROOT / "data/processed/probes.jsonl")}
    tag = f"_{cfg['run_tag']}" if cfg.get("run_tag") else ""  # robustness runs write to their own files
    out_path = ROOT / f"experiments/results/generation_{split_name}{tag}.jsonl"
    uid = np.array([r["uid"] for r in corpus.steps])
    uid_pos = {u: i for i, u in enumerate(uid)}

    def score(plan, cited, e):
        p, g = probes[e], gold[e]
        # receptacle types whose placement FAILED in the target episode (not the correction steps)
        wrong = {corpus.steps[uid_pos[u]]["target_type"] for u in g["evidence_uids"]
                 if corpus.steps[uid_pos[u]]["action_type"] == "PutObject" and not corpus.steps[uid_pos[u]]["success"]}
        return evaluate(plan, cited, g, wrong, lambda o, sc=p["scene"]: corpus.type_of(sc, o),
                        lambda o, sc=p["scene"]: (sc, o) in (corpus.obj_types or {}))

    if args.rescore:
        rows = [json.loads(l) for l in open(out_path)]
        rows = [{**r, **score(r["plan"], r["cited"], r["episode_id"])} for r in rows]
        with open(out_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        report(rows, list(dict.fromkeys(r["system"] for r in rows)), cfg.get("comparisons", []))
        return
    targets = pick_targets(json.load(open(ROOT / "data/manifests/split.json"))[split_name], gold,
                           cfg["n_per_family"], cfg["sample_seed"])
    if cfg.get("families"):
        targets = [t for t in targets if gold[t]["family"] in cfg["families"]]
    if args.limit:
        targets = targets[: args.limit]
    # a system is a ranking spec, or {rank: spec, lessons: true} to also show top lessons in the prompt
    # a system is a ranking spec or a dict: {rank: spec, lessons: bool, max_lines: int, oracle_first: bool}
    #   oracle_first: gold evidence placed first, rest of the budget filled by `rank` (diluted oracle)
    systems = {k: {"lessons": False, "max_lines": MAX_LINES, "oracle_first": False,
                   **(v if isinstance(v, dict) else {"rank": v})} for k, v in cfg["systems"].items()}
    use_alias = bool(cfg.get("aliases", False))
    # rank ["random"]: placebo filler, steps drawn uniformly from OTHER episodes of the store (seeded per target);
    # with oracle_first the gold evidence (+ neighbours) comes first and random filler fills the budget
    names = [c for c in components_needed({k: v["rank"] for k, v in systems.items()}) if c not in ("oracle", "random")]
    if any(v["lessons"] for v in systems.values()) and "semantic" not in names:
        names.append("semantic")
    comps = build(corpus, names)
    llm = None
    if not args.dry_run:
        from hem.llm.client import LLMClient, parse_json

        from hem.llm.client import load_models_config

        mcfg = load_models_config()
        mcfg.update(cfg.get("model_overrides") or {})  # e.g. second-model robustness run
        llm = LLMClient(mcfg)
        if cfg.get("model_overrides"):
            print(f"model overrides: {cfg['model_overrides']}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows, t0, coverage, cov_rows, emitted, gold_pos = [], time.time(), {}, [], [], {}
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=int(cfg.get("parallel", 1)))  # 1 = sequential (dev v1/v2 runs); 4 = LM Studio slots (1.55x)
    for n, e in enumerate(targets, 1):
        p, g = probes[e], gold[e]
        q = Query(p["instruction"], p["scene"])
        idx = lifelong_memory(corpus, e, p["scene"], cfg["memory_size"], cfg["seed"], gold)
        tb = np.random.default_rng([cfg["seed"], zlib.crc32(e.encode())]).permutation(len(idx))
        cache = {c: comps[c].score(q, idx) for c in names if c != "semantic" or c in components_needed(
            {k: v["rank"] for k, v in systems.items()})}
        obj_ids = scene_object_ids(corpus, idx, p["scene"])
        is_gold = np.isin(uid[idx], g["evidence_uids"]).astype(np.float64)
        ep_of_idx = np.array([corpus.steps[int(i)]["episode_id"] for i in idx])
        jobs = []  # (sys_name, ctx, al, prompt, in_ctx): prompts are built first, LLM calls may run concurrently
        for sys_name, sysdef in systems.items():
            spec, ml = sysdef["rank"], sysdef["max_lines"]
            if not spec:
                ctx = build_context(corpus, idx, None)
            elif spec == ["oracle"]:
                ctx = build_context(corpus, idx, is_gold, max_lines=ml, only_positive=True)
            elif spec == ["random"]:
                rr = np.random.default_rng([cfg["seed"], zlib.crc32(e.encode()), 7]).random(len(idx)) + 1e-3
                rr[ep_of_idx == e] = 0.0  # never the target episode (its steps could neighbour the gold evidence)
                if sysdef["oracle_first"]:
                    rr = rr + is_gold * 2.0
                ctx = build_context(corpus, idx, rr, max_lines=ml, only_positive=True)
            else:
                s = fuse(spec, cache, cfg["rrf_k"], tb)
                if sysdef.get("own_household"):  # post hoc: gold kept, filler only from the target household
                    s = own_household_scores(s, is_gold, ep_of_idx == e)
                elif sysdef["oracle_first"]:
                    s = is_gold * (np.abs(s).max() + 1.0) * 2 + s
                lessons = comps["semantic"].top_lessons(q, idx, cfg["top_lessons"]) if sysdef["lessons"] else None
                ctx = build_context(corpus, idx, s, lessons, max_lines=ml,
                                    only_positive=bool(sysdef.get("own_household")))
            if sysdef.get("gold_position"):  # post hoc: target-episode lines as one block at the start / end
                ctx = place_block(ctx, [corpus.steps[uid_pos[u]]["episode_id"] == e for u in ctx.line_uids],
                                  sysdef["gold_position"])
            if use_alias:
                al = Aliases(corpus, p["scene"], obj_ids)
                shown_ctx = alias_context(ctx, al)
                objs = [al.label(o) for o in obj_ids]
            else:
                al, shown_ctx, objs = None, ctx, scene_objects(corpus, idx, p["scene"])
            prompt = render_prompt(p["instruction"], p["scene"], objs, shown_ctx, aliases=use_alias)
            if sysdef.get("paraphrase"):
                prompt = paraphrase_prompt(prompt)
            in_ctx = float(bool(set(g["evidence_uids"]) & set(ctx.line_uids + ctx.lesson_sources)))
            if args.dry_run:
                coverage.setdefault((g["family"], sys_name), []).append(in_ctx); cov_rows.append((e, sys_name, in_ctx))
                gp = [k for k, u in enumerate(ctx.line_uids) if u in set(g["evidence_uids"])]
                if gp:  # relative position of the first gold line in the prompt (0 = first line, 1 = last)
                    gold_pos.setdefault(sys_name, []).append(gp[0] / max(1, len(ctx.lines) - 1))
                if n == 1 and args.limit:
                    print(f"\n######## {sys_name} ({len(ctx.lines)} lines, ~{len(prompt) // 4} tokens)\n{prompt}")
                continue
            prompt += cfg.get("user_suffix", "")  # e.g. "/no_think" for Qwen3 (thinking switch, not content)
            jobs.append((sys_name, ctx, al, prompt, in_ctx))
        if args.emit_requests:
            emitted += [{"system": SYSTEM, "user": j[3], "max_tokens": 500, "tag": f"plan:{j[0]}", "episode_id": e}
                        for j in jobs]
            continue
        replies = list(pool.map(lambda j: llm.chat(SYSTEM, j[3], max_tokens=500, tag=f"plan:{j[0]}"), jobs)) if jobs else []
        for (sys_name, ctx, al, prompt, in_ctx), reply in zip(jobs, replies):
            js = parse_json(reply) or {}
            cited = cited_uids(js.get("evidence"), ctx)
            cited_text = []  # what the cited ids pointed to (for human annotation)
            for ev in js.get("evidence") or []:
                ev = str(ev).strip().lower().strip("[]")
                if ev[1:].isdigit():
                    k = int(ev[1:]) - 1
                    if ev[0] == "m" and 0 <= k < len(ctx.lines):
                        cited_text.append(f"[m{k + 1}] {ctx.lines[k]}")
                    elif ev[0] == "l" and 0 <= k < len(ctx.lessons):
                        cited_text.append(f"[l{k + 1}] {ctx.lessons[k]}")
            plan = resolve_plan(js.get("plan"), al) if al else js.get("plan")
            expl = js.get("explanation")
            if al and isinstance(expl, str):  # readable for the annotator: handle -> handle[simulator id]
                expl = re.sub(r"\b[A-Za-z]+_\d+\b", lambda mm: f"{mm.group(0)}[{al.to_id[mm.group(0).lower()]}]"
                              if mm.group(0).lower() in al.to_id else mm.group(0), expl)
            m = score(plan, cited, e)
            rows.append({"episode_id": e, "family": g["family"], "system": sys_name,
                         "rule_text_in_feedback": g["rule_text_in_feedback"], **m,
                         "plan": plan, "plan_raw": js.get("plan"), "explanation": expl, "cited": cited,
                         "cited_text": cited_text, "n_context_lines": len(ctx.lines),
                         "evidence_in_context": in_ctx, "reply": reply})
        if not args.dry_run:
            el = time.time() - t0
            print(f"  {n}/{len(targets)} targets  {el / n:.0f}s/target  eta {el / n * (len(targets) - n) / 60:.0f} min",
                  flush=True)
    if args.emit_requests:
        with open(args.emit_requests, "w") as f:
            for r in emitted:
                f.write(json.dumps(r) + "\n")
        print(f"{len(emitted)} requests -> {args.emit_requests}")
        return
    if args.dry_run:
        print("\nfraction of targets whose gold evidence is in the prompt context")
        for k in sorted(coverage):
            print(f"  {k[0]:28s} {k[1]:16s} {np.mean(coverage[k]):.3f}  n={len(coverage[k])}")
        json.dump(cov_rows, open(out_path.with_name(f"context_coverage_{split_name}{tag}.json"), "w"))
        if gold_pos:
            print("\nrelative position of the first gold line in the prompt (0 = first, 1 = last)")
            for k, v in gold_pos.items():
                q = np.percentile(v, [25, 50, 75])
                print(f"  {k:24s} n={len(v):3d}  quartiles {q[0]:.2f} {q[1]:.2f} {q[2]:.2f}  "
                      f"first third {np.mean(np.array(v) < 1 / 3):.2f}  last third {np.mean(np.array(v) > 2 / 3):.2f}")
        return
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"\n{out_path.relative_to(ROOT)}")
    report(rows, list(systems), cfg.get("comparisons", []))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b, c."""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(rows, a: str, b: str, fam: str, metric: str, n_boot: int = 10000, seed: int = 0):
    """Paired difference mean(a) - mean(b) over the targets both systems were run on."""
    va = {r["episode_id"]: float(r[metric]) for r in rows if r["system"] == a and r["family"] == fam}
    vb = {r["episode_id"]: float(r[metric]) for r in rows if r["system"] == b and r["family"] == fam}
    ks = sorted(set(va) & set(vb))
    if not ks:
        return None
    d = np.array([va[k] - vb[k] for k in ks])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    nb, nc = int((d > 0).sum()), int((d < 0).sum())
    return {"n": len(ks), "diff": float(d.mean()), "ci": [float(lo), float(hi)], "a_only": nb, "b_only": nc,
            "p_mcnemar": mcnemar_exact(nb, nc)}


def holm(ps: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (same order as input)."""
    m, order = len(ps), sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [1.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def report(rows, systems, comparisons=()):
    metrics = ("success", "err", "evidence_hit", "grounded")
    holm_tab = {}
    for fam in ("interaction_experience", "experience_generalization"):
        for a, b in comparisons:
            for metric in ("success", "err"):
                r = paired(rows, a, b, fam, metric)
                if r:
                    holm_tab[(fam, a, b, metric)] = r
    keys = list(holm_tab)
    for k, p in zip(keys, holm([holm_tab[k]["p_mcnemar"] for k in keys])):
        holm_tab[k]["p_holm"] = p
    out = ROOT / "experiments/results" / "paired_last_report.json"
    json.dump([{"family": k[0], "a": k[1], "b": k[2], "metric": k[3], **v} for k, v in holm_tab.items()],
              open(out, "w"), indent=1)
    for fam in ("interaction_experience", "experience_generalization"):
        print(f"\n== {fam}")
        print(f"{'system':14s}" + "".join(f"{m:>22s}" for m in metrics))
        for sys_name in systems:
            sel = [r for r in rows if r["system"] == sys_name and r["family"] == fam]
            if not sel:
                continue
            line = f"{sys_name:14s}"
            for m in metrics:
                v = np.array([float(r[m]) for r in sel])
                lo, hi = bootstrap_ci(v)
                line += f"{v.mean():>10.3f} [{lo:.2f},{hi:.2f}]"
            print(line)
        if comparisons:
            print("  paired differences (a - b), 95% paired-bootstrap CI, exact McNemar p, Holm-adjusted p "
                  "(family of all comparisons x {success, err} x both task families)")
            for a, b in comparisons:
                for metric in ("success", "err"):
                    r = holm_tab.get((fam, a, b, metric))
                    if r:
                        print(f"  {a:>16s} - {b:<16s} {metric:8s} {r['diff']:+.3f} [{r['ci'][0]:+.2f},{r['ci'][1]:+.2f}]"
                              f"  discordant {r['a_only']}/{r['b_only']}  p={r['p_mcnemar']:.3f}"
                              f"  p_holm={r['p_holm']:.3f}  n={r['n']}")


if __name__ == "__main__":
    main()
