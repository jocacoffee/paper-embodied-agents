# Runbook — what to run, in order

All commands from the repo root. Everything is cached/resumable: re-running costs nothing for
finished items. Check free RAM first (`memory_pressure | tail -1`); LM Studio needs ~6–8 GB for
`qwen3.5-9b` plus ~0.3 GB for the embedding model.

| # | Step | Command | Needs | Est. time (M1 Pro, to be measured) |
|---|---|---|---|---|
| 0 | tests | `uv run pytest -q` | — | 10 s |
| 1 | retrieval, no LLM (dev) | `uv run python scripts/run_retrieval.py --split dev` | — | 30 s |
| 2 | embeddings smoke test | `uv run python scripts/embed_corpus.py --limit 500` | LM Studio + nomic embed loaded | <1 min |
| 3 | embeddings (42.5k texts) | `uv run python scripts/embed_corpus.py` | same | ~5–15 min |
| 4 | lessons smoke test | `uv run python scripts/build_lessons.py --limit 5 --show` | LM Studio + chat model | ~1 min |
| 5 | lessons (924 failures) | `uv run python scripts/build_lessons.py` | same | ~1.5–2.5 h |
| 6 | full retrieval (dev) | `uv run python scripts/run_retrieval.py --config configs/retrieval_full.yaml --split dev` | 3, 5 | ~1–2 min |
| 7 | generation smoke test | `uv run python scripts/run_generation.py --limit 2` | 3, 5 | ~3 min |
| 8 | generation (dev, 30 targets x 6 systems) | `uv run python scripts/run_generation.py` | 3, 5 | ~45 min |
| 9 | **freeze**: no more design changes | — | — | — |
| 10 | retrieval (test, 436 targets) | `uv run python scripts/run_retrieval.py --config configs/retrieval_full.yaml --split test` | 9 | ~10 min |
| 11 | generation (test) | set `split: test`, `n_per_family: 100` in configs/generation.yaml, then `uv run python scripts/run_generation.py` | 9 | ~5 h (1,200 calls) |

Rules
- Steps 1–8 are the only place where design changes are allowed (dev split).
- Test is run once, after step 9. Any later change must be reported as such.
- Before step 11, measure s/call in step 8 and re-estimate; reduce `n_per_family` if needed.
