"""Fill the LLM cache through a batch API (50% price), then rerun run_generation.py.

Providers: anthropic (Message Batches API, official SDK) and gemini (Batch API, file-based JSONL route:
upload -> batchGenerateContent -> poll -> download; each result line carries the request key).

Workflow (post-hoc API planners, see configs/generation_api_*.yaml):
  1. uv run python scripts/run_generation.py --config C --emit-requests R.jsonl     (no LLM calls)
  2. uv run python scripts/api_batch.py --config C --requests R.jsonl --estimate    (token count -> cost bound)
  3. uv run python scripts/api_batch.py --config C --requests R.jsonl --submit      (one batch, only cache misses)
  4. uv run python scripts/api_batch.py --config C --collect                        (poll; results -> cache)
  5. uv run python scripts/run_generation.py --config C                             (all replies from the cache)
Custom ids are the cache keys, so results map back to requests exactly. Usage is logged per request.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request

import yaml

from hem.llm.client import LLMClient, load_models_config
from hem.memory.store import ROOT

PRICES = {  # USD per 1M tokens, standard (batch = 50%); Anthropic list prices, 2026-11
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-opus-5-5": (4.0, 20.0),
}
GEM = "https://generativelanguage.googleapis.com"


def _g(method: str, url: str, body: bytes | None = None, headers: dict | None = None, raw: bool = False):
    h = {"x-goog-api-key": os.environ["GEMINI_API_KEY"], **(headers or {})}
    req = urllib.request.Request(url, data=body, method=method, headers=h)
    with urllib.request.urlopen(req, timeout=600) as r:
        data = r.read()
        return (data, dict(r.headers)) if raw else json.loads(data)


def _find(d, names):
    """First value of any key in `names`, searched recursively (the docs disagree on the exact path)."""
    if isinstance(d, dict):
        for n in names:
            if n in d and isinstance(d[n], str):
                return d[n]
        for v in d.values():
            r = _find(v, names)
            if r:
                return r
    return None


def gemini_submit(llm, todo: dict, tag: str, path) -> str:
    jl = "".join(json.dumps({"key": k, "request": body}) + "\n" for k, (body, _) in todo.items()).encode()
    _, hdr = _g("POST", f"{GEM}/upload/v1beta/files", json.dumps({"file": {"display_name": tag}}).encode(), {
        "X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(len(jl)), "X-Goog-Upload-Header-Content-Type": "application/jsonl",
        "Content-Type": "application/json"}, raw=True)
    up = {k.lower(): v for k, v in hdr.items()}["x-goog-upload-url"]
    req = urllib.request.Request(up, data=jl, method="POST", headers={
        "X-Goog-Upload-Offset": "0", "X-Goog-Upload-Command": "upload, finalize", "Content-Length": str(len(jl))})
    with urllib.request.urlopen(req, timeout=600) as r:
        fname = json.loads(r.read())["file"]["name"]
    resp = _g("POST", f"{GEM}/v1beta/models/{llm.chat_model}:batchGenerateContent", json.dumps(
        {"batch": {"display_name": tag, "input_config": {"file_name": fname}}}).encode(),
        {"Content-Type": "application/json"})
    return resp["name"]


def gemini_collect(llm, b: dict) -> tuple[int, int]:
    while True:
        st = _g("GET", f"{GEM}/v1beta/{b['id']}")
        state = st.get("state") or (st.get("metadata") or {}).get("state")
        if state in ("JOB_STATE_SUCCEEDED", "BATCH_STATE_SUCCEEDED") or (st.get("done") and "error" not in st):
            break
        if state and any(x in state for x in ("FAILED", "CANCELLED", "EXPIRED")) or "error" in st:
            raise RuntimeError(f"gemini batch {b['id']}: {state} {st.get('error')}")
        print(f"  {b['id']}: {state}", flush=True)
        time.sleep(60)
    # search the output-file key over the whole object first: a plain "fileName" also names the INPUT file
    fname = _find(st, ("responsesFile",)) or _find(st.get("dest") or {}, ("fileName",))
    data, _ = _g("GET", f"{GEM}/download/v1beta/{fname}:download?alt=media", raw=True)
    ok = bad = 0
    usage_lines = []
    for line in data.decode().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        k = r.get("key") or (r.get("metadata") or {}).get("key")
        if "response" not in r:
            bad += 1
            continue
        text, usage = llm.gemini_text(r["response"])
        if text and k:
            llm.cache.put(k, text)
            ok += 1
        else:
            bad += 1
        usage_lines.append(json.dumps({"tag": b["tags"].get(k, ""), "model": llm.chat_model, "provider": "gemini",
                                       "batch": True, "usage": usage}))
    with open(llm.log_path, "a") as f:
        f.write("".join(u + "\n" for u in usage_lines))
    return ok, bad


def client_for(cfg_path: str) -> tuple[LLMClient, dict]:
    cfg = yaml.safe_load(open(cfg_path))
    mcfg = load_models_config()
    mcfg.update(cfg.get("model_overrides") or {})
    return LLMClient(mcfg), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--requests", default="")
    ap.add_argument("--estimate", action="store_true", help="count input tokens of the cache misses (free)")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()
    llm, cfg = client_for(args.config)
    assert llm.provider in ("anthropic", "gemini")
    state_path = ROOT / f"experiments/batches/{cfg['run_tag']}.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    client = llm.anthropic_client() if llm.provider == "anthropic" else None

    if args.estimate or args.submit:
        reqs = [json.loads(l) for l in open(args.requests)]
        todo, seen = {}, set()
        for r in reqs:
            k, body = llm.chat_request(r["system"], r["user"], r["max_tokens"])
            if k in seen or llm.cache.get(k) is not None:
                continue
            seen.add(k)
            todo[k] = (body, r["tag"])
        print(f"{len(reqs)} requests, {len(todo)} not in cache")
        if args.estimate and llm.provider == "anthropic":
            tot = 0
            for body, _ in list(todo.values()):
                c = client.messages.count_tokens(**{k: v for k, v in body.items() if k not in ("max_tokens",)})
                tot += c.input_tokens
            pin, pout = PRICES.get(llm.chat_model, (0, 0))
            print(f"input tokens {tot:,}  -> batch input cost ${tot / 1e6 * pin / 2:.2f} "
                  f"(output billed separately; see the smoke test for output tokens per call)")
            return
        if llm.provider == "gemini":
            bid = gemini_submit(llm, todo, cfg["run_tag"], state_path)
        else:
            from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
            from anthropic.types.messages.batch_create_params import Request
            bid = client.messages.batches.create(requests=[
                Request(custom_id=k, params=MessageCreateParamsNonStreaming(**body))
                for k, (body, _) in todo.items()]).id
        state = json.load(open(state_path)) if state_path.exists() else {"batches": []}
        state["batches"].append({"id": bid, "n": len(todo), "tags": {k: t for k, (_, t) in todo.items()},
                                 "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
        json.dump(state, open(state_path, "w"), indent=1)
        print(f"submitted batch {bid} ({len(todo)} requests); state -> {state_path.relative_to(ROOT)}")
        return

    if args.collect:
        state = json.load(open(state_path))
        for b in state["batches"]:
            if b.get("collected"):
                continue
            if llm.provider == "gemini":
                ok, bad = gemini_collect(llm, b)
                b["collected"], b["ok"], b["failed"] = True, ok, bad
                json.dump(state, open(state_path, "w"), indent=1)
                print(f"batch {b['id']}: {ok} cached, {bad} failed/empty (rerun --submit to retry the misses)")
                continue
            while True:
                st = client.messages.batches.retrieve(b["id"])
                if st.processing_status == "ended":
                    break
                rc = st.request_counts
                print(f"  {b['id']}: {st.processing_status}  processing={rc.processing} succeeded={rc.succeeded}",
                      flush=True)
                time.sleep(60)
            ok = bad = 0
            usage_lines = []
            for res in client.messages.batches.results(b["id"]):
                if res.result.type != "succeeded":
                    bad += 1
                    continue
                text, usage = LLMClient.anthropic_text(res.result.message)
                if text:
                    llm.cache.put(res.custom_id, text)
                    ok += 1
                else:
                    bad += 1
                usage_lines.append(json.dumps({"tag": b["tags"].get(res.custom_id, ""), "model": llm.chat_model,
                                               "provider": "anthropic", "batch": True, "usage": usage}))
            with open(llm.log_path, "a") as f:
                f.write("".join(u + "\n" for u in usage_lines))
            b["collected"], b["ok"], b["failed"] = True, ok, bad
            json.dump(state, open(state_path, "w"), indent=1)
            print(f"batch {b['id']}: {ok} cached, {bad} failed/empty (rerun --submit to retry the misses)")


if __name__ == "__main__":
    main()
