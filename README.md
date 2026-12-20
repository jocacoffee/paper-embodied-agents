# Retrieved, Diluted, or Overridden? Diagnosing Lifelong Episodic Memory for Embodied LLM Agents

Code, configurations, results and paper source for the paper of the same name
(Context4Agents workshop at WSDM 2027, accepted).

The study treats embodied memory as retrieval-augmented planning over a lifelong episodic store built
from [EmbodiedMemory-Bench](https://huggingface.co/datasets/lzLiang/EmbodiedMemoryBench): each test
episode is mixed with all of the roughly 700 other compatible episodes. A diluted-oracle condition
separates retrieval failure from use failure, and a random-context control separates context length
from content. Everything is text-only and scored offline with plan-level proxies, not the official
simulator metrics.

## Layout

| Path | Contents |
|---|---|
| `src/hem/` | ingestion, memory store, retrievers (BM25, structured, dense, RRF), planner, metrics, LLM client |
| `scripts/` | entry points (download, retrieval, lessons, embeddings, generation, batch API, annotation) |
| `configs/` | retrieval and generation configs; one file per planner run |
| `tests/` | unit tests, including split-leakage checks |
| `experiments/FROZEN` | sha256 of code and configs frozen before any test-split LLM call |
| `experiments/results/` | per-probe generation results for every planner and condition |
| `experiments/annotation/` | blind human-annotation items, key, labels and scores |
| `docs/` | dataset analysis, development log, full test results (incl. post-hoc analyses) |
| `paper/` | LaTeX source, bibliography and PDF |

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11–3.12.

```bash
uv sync
uv run pytest -q
```

Local models are served by [LM Studio](https://lmstudio.ai/) at `http://localhost:1234/v1`
(`configs/models.yaml`): `qwen/qwen3.5-9b` (main planner, thinking off), `qwen/qwen3-14b`,
`mistralai/ministral-3-8b` (Instruct 2512), and `text-embedding-nomic-embed-text-v1.5`. The API planners
need `ANTHROPIC_API_KEY` or `GEMINI_API_KEY` in the environment; keys are never stored in files.

## Data

```bash
scripts/download_episode_jsons.sh interaction_experience experience_generalization
```

This fetches only the episode JSON files (no images) at a pinned dataset revision. The 300 distractor
episodes are listed in `data/manifests/distractors.paths`; download them into
`data/raw/emembench_distractors/` from the same revision, then build the store:

```bash
uv run python -m hem.ingestion.ingest
```

## Reproducing the paper

`RUNBOOK.md` lists the full pipeline in order. In short:

| Paper | Command |
|---|---|
| Retrieval results (§5, Appendix A) | `uv run python scripts/embed_corpus.py`, `uv run python scripts/build_lessons.py`, then `uv run python scripts/run_retrieval.py --config configs/retrieval_full.yaml --split test` |
| Main generation results, 9B (§6–7) | `uv run python scripts/run_generation.py --config configs/generation.yaml --split test` |
| Random-context controls (post hoc) | `uv run python scripts/run_generation.py --config configs/generation_placebo.yaml --split test` |
| Other open planners (§8) | `configs/generation_qwen3-14b.yaml`, `configs/generation_qwen3-14b_random.yaml`, `configs/generation_ministral3-8b.yaml` |
| Budget and position conditions, engine 1.11.0 (§6, Appendix F, post hoc) | `uv run python scripts/run_generation.py --config configs/generation_position_dilution_mlx111.yaml --split test` |
| Controls added after review (§6–7, Appendix F, post hoc) | `uv run python scripts/run_generation.py --config configs/generation_review_controls.yaml --split test`, then `uv run python scripts/posthoc_review_controls.py` |
| Frontier planners (§8, post hoc) | `configs/generation_api_*.yaml` via `scripts/api_batch.py` (see its docstring) |
| Targets outside the scene (§8, post hoc) | `uv run python scripts/posthoc_perceived_targets.py` |
| Human check (§8, Appendix D) | `uv run python scripts/score_annotation.py --split test` |
| Symbolic execution of all saved plans (§8, Appendix E, post hoc) | `uv run python scripts/run_symbolic_exec.py` |

LLM replies are cached locally by request hash, so re-running a finished configuration makes no calls.
The cache (about 1 GB) is not in this repository.
The saved files in `experiments/results/` hold every plan, explanation and score, so the tables can
be recomputed without any model (`run_generation.py --rescore`).

## Protocol notes

- The design was frozen on a development split before any test-split LLM call (`experiments/FROZEN`).
- Runs and analyses added after the test results (Ministral 3 8B, the frontier models, all random
  controls, the controls added after review, the perceived-target scoring, the symbolic execution and the human check) are marked post hoc in the configs,
  `docs/results_test.md` and the paper.
- An AI coding assistant (Claude, Anthropic) was used to write and debug the code and run the analyses.

## License

Code: MIT (see `LICENSE`). Files derived from EmbodiedMemory-Bench (`data/manifests/`,
`experiments/results/`, `experiments/annotation/`) keep the dataset's license, CC BY-NC 4.0, with
attribution to its authors.

`scripts/thor/` holds the AI2-THOR scripts used for the paper's Figure 5 and the replay videos (separate
environment: `pip install ai2thor pillow imageio imageio-ffmpeg`; the simulator build is downloaded on first use).
