"""Level-1 semantic memory: one LLM lesson per failure event (924 events). Resumable.

Cost estimate (measure with --limit first): ~924 chat calls, ~450 prompt + ~150 output tokens each.
Usage: uv run python scripts/build_lessons.py [--limit N]
"""
from __future__ import annotations

import argparse
import time

from hem.llm.client import LLMClient
from hem.memory.semantic import extract_lesson, failure_events, load_lessons, render_window, save_lesson
from hem.memory.store import Corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="print prompt windows and lessons")
    args = ap.parse_args()
    corpus = Corpus.load()
    llm = LLMClient()
    done = {l.source_uid for l in load_lessons()}
    events = [i for i in failure_events(corpus) if corpus.steps[i]["uid"] not in done]
    if args.limit:
        events = events[: args.limit]
    print(f"{len(done)} lessons exist; extracting {len(events)} with {llm.chat_model}")
    t0 = time.time()
    n_bad = 0
    for n, i in enumerate(events, 1):
        les = extract_lesson(corpus, i, llm)
        save_lesson(les)
        n_bad += not les.parse_ok
        if args.show:
            print("\n" + render_window(corpus, i) + "\n -> " + les.text())
        if n % 20 == 0 or n == len(events):
            el = time.time() - t0
            print(f"  {n}/{len(events)}  {el / n:.1f}s/call  eta {el / n * (len(events) - n) / 60:.0f} min  parse_fail={n_bad}", flush=True)


if __name__ == "__main__":
    main()
