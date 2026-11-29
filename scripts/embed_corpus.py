"""Embed every memory step (canonical text) once; save aligned matrix for the dense retriever.

Requires LM Studio running with the embedding model in configs/models.yaml.
Cost: ~42.5k unique texts (~110 chars each). Resumable: embeddings are cached in sqlite.
Usage: uv run python scripts/embed_corpus.py [--limit N]   (--limit for a quick smoke test)
"""
from __future__ import annotations

import argparse
import hashlib
import time

import numpy as np

from hem.llm.client import LLMClient
from hem.memory.store import ROOT, Corpus


def emb_path(model: str):
    return ROOT / f"experiments/cache/step_emb_{model.replace('/', '_')}.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    corpus = Corpus.load()
    cli = LLMClient()
    uniq = sorted(set(corpus.texts))
    if args.limit:
        uniq = uniq[: args.limit]
    print(f"{len(uniq)} unique texts -> {cli.embed_model}")
    t0 = time.time()
    vecs = {}
    chunk = 2048
    for s in range(0, len(uniq), chunk):
        part = uniq[s : s + chunk]
        for t, v in zip(part, cli.embed(part)):
            vecs[t] = v
        el = time.time() - t0
        print(f"  {s + len(part)}/{len(uniq)}  {el:.0f}s  ({(s + len(part)) / el:.0f} texts/s)", flush=True)
    if args.limit:
        print("smoke test only; not saving matrix")
        return
    E = np.stack([vecs[t] for t in corpus.texts]).astype(np.float32)
    digest = hashlib.sha256("\n".join(corpus.texts).encode()).hexdigest()
    np.savez_compressed(emb_path(cli.embed_model), E=E, texts_sha256=digest)
    print(f"saved {E.shape} -> {emb_path(cli.embed_model).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
