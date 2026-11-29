# Retrieval experiment — DEV split (design iteration log)

Status 2026-11-25 ~22h. **Dev split only** (15 interaction_experience + 15 experience_generalization
targets). Numbers here guided design decisions and must NOT be reported as final results.
The test split (436 targets) is run once, after all components (incl. dense + semantic memory) are frozen.

Run: `uv run python scripts/run_retrieval.py --split dev` (config `configs/retrieval.yaml`, ~30 s, CPU only).
Per-query output: `experiments/results/retrieval_dev_per_query.jsonl`. 3 seeds (distractor sampling +
tie-break), mean over seeds per query, then mean and 95% bootstrap CI over queries.

## Setting
Lifelong memory = target episode + K compatible episodes (memory-only distractor pool + all other
benchmark episodes), seeded random order. Gold = steps with the planted memory event (failure).
Memory text rendered canonically (no scripted `natural_language`, see dataset_analysis §5.2).

## Design decisions taken on dev (in order)

1. **v1 pool = 300 distractors excluding the probe scene → too easy.** Excluding every episode that
   visits the probe scene made a scene filter isolate the target: structured MRR = 1.0 for all K.
   Unrealistic (a robot revisits the same kitchen). → v2.
2. **v2 pool = distractors + other benchmark episodes, conflict-filtered** (store.compatible_pool):
   only episodes that contradict the target are dropped (L2: successful `Open` of the locked object in
   the probe scene; L3: placements/habits on the same object types). Pool 696–765 episodes; median
   1–2 pool episodes visit the probe scene; other "Locked" failures exist (hard negatives).
3. **Tie-break** changed from timeline position to a seeded random permutation (position favoured
   early episodes); `hash()` replaced by `crc32` for reproducibility.
4. **Equal-weight RRF dilutes the strong component** → added filter-then-rank `cascade` fusion.

Structured retriever weights (scene 4, room 1, entity 1, failure 2) were fixed before any run and
not tuned.

## Dev results (v2), MRR (95% CI); K = number of extra episodes in memory (-1 = all, ~700–765)

| system | L2 K=0 | L2 K=50 | L2 K=all | L3 K=0 | L3 K=50 | L3 K=all |
|---|---|---|---|---|---|---|
| BM25 | 0.80 | 0.04 | 0.002 | 0.84 | 0.29 | 0.056 |
| recency (temporal prior) | 0.03 | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 |
| structured (scene+entity+failure) | 1.00 | 1.00 | 0.97 | 0.89 | 0.10 | 0.006 |
| structured w/o failure salience | 0.14 | 0.16 | 0.10 | 0.09 | 0.00 | 0.00 |
| graph (2-hop spreading activation) | 0.05 | 0.05 | 0.04 | 0.12 | 0.00 | 0.00 |
| RRF(bm25, structured, graph) | 0.49 | 0.27 | 0.18 | 0.47 | 0.08 | 0.02 |
| cascade(structured > bm25) | 1.00 | 1.00 | 1.00 | 0.97 | 0.28 | 0.024 |
| cascade(structured > bm25+graph) | 1.00 | 1.00 | 0.97 | 0.97 | 0.33 | 0.019 |

Latency per query (memory up to ~65k steps): BM25 0.9 ms, structured 1.4 ms, graph 1.6 ms.

## Reading (provisional, dev n=15 per family)
- **Content similarity alone does not scale**: BM25 collapses as memory grows (L2 0.80 → 0.002).
- **L2 is solved by structured episodic cues**, and the ablation shows *failure salience* is the
  decisive cue (0.97 vs 0.10 without it). Caveat: in L2 the relevant failure is almost always the only
  failure in the probe scene — this is partly a property of the benchmark, must be stated.
- **L3 (generalization) is unsolved by every non-semantic method**: the probe object (e.g. ScrubBrush)
  differs from the remembered objects (SoapBottle, SoapBar), so linking them needs semantic knowledge.
  This is the gap the dense retriever and LLM-consolidated semantic memory (H4) are meant to address.
- **Recency is uninformative here** (target at random position by design; probes are not temporal
  questions). H2 cannot be tested at the retrieval level with these probes; temporal structure can
  still matter downstream (context windows around retrieved events, e.g. the correction after a
  failure in L3).
- **Graph spreading activation over entity co-occurrence adds nothing**, and equal-weight RRF with
  weak components hurts. Negative results for H3 as operationalised here.

## Design log, 2026-11-26 (dev only; LLM stage)

1. **Thinking mode off.** Qwen3.5-9B spent 299/299 completion tokens on reasoning with a 300-token
   budget (5/5 lessons unparseable). Fixed with `reasoning_effort: none` (configs/models.yaml); empty
   replies are no longer cached.
2. **Lesson window restricted to the failure's scene.** v1 lessons read the `LeaveRoom` step after an L2
   failure and reported "correct location: LivingRoom" (5/5). The prompt now asks for the receptacle
   where the same object was put afterwards, else null, and forbids invented keys/tools.
3. **Deterministic grounding of `correct_location`.** Measured on all 608 L3 lessons (v2): when the
   window shows the correction, the LLM's location is right in 453/459 (98.7%); when it does not, the
   LLM still states a location in 47/149 (32%). `ground_lessons` keeps a location only if the window
   shows a successful PutObject to that type after the failure. No effect on retrieval MRR
   (0.085 vs 0.085, L3 K=all); it changes what the LLM is shown.
4. **Object types from perception (ingestion bug).** ProcTHOR sub-part ids carry the parent's name
   (`Dresser|2|1___0` is a Drawer; `Sink|…___0` a SinkBasin; `TVStand|…___0` a Shelf). Types are now
   resolved from the robot's own perception (`visible_objects[].object_type`, keyed by scene+id since
   ids repeat across houses). Before the fix, L3 corrections into drawers were rendered as "Dresser"
   and L3 success was mis-scored. Distractor ingestion moved into `ingest.run` (was ad hoc).
5. **Context window 2 before / 3 after** each retrieved step (was ±2): the L3 correction PutObject lands
   3 steps after the failure, so with ±2 no system, not even the oracle, saw where the object went.
6. **Prompt**: "for PutObject the target is the receptacle" (the LLM put the held object as target).
7. **L3 err metric**: wrong types = receptacles of FAILED PutObjects among the gold evidence (was all
   evidence steps, incl. the correction itself).

## Dev retrieval with embeddings and lessons (after the type fix), K=all (~700–765 episodes)

| system | L2 MRR | L2 Hit@5 | L3 MRR | L3 Hit@5 |
|---|---|---|---|---|
| BM25 | 0.002 | 0.00 | 0.056 | 0.16 |
| structured | 0.967 | 1.00 | 0.006 | 0.00 |
| cascade(structured>bm25) | 1.000 | 1.00 | 0.024 | 0.07 |
| dense (nomic-embed v1.5) | 0.002 | 0.00 | **0.303** | 0.33 |
| semantic (grounded lessons, dense) | 0.002 | 0.00 | 0.104 | 0.13 |
| semantic, no grounding | 0.002 | 0.00 | 0.125 | 0.20 |
| cascade(structured>dense) | 0.967 | 1.00 | 0.013 | 0.00 |
| **RRF(cascade(structured>bm25), dense)** = `hybrid` | 0.277 | **0.47** | 0.159 | **0.38** |
| RRF(cascade, dense, semantic) | 0.059 | 0.00 | 0.210 | 0.33 |

- Dense is the only method that degrades gracefully on L3 (0.86 at K=0 → 0.30 at K=all).
- Putting structured in front of dense (cascade) destroys L3: L3 memories also contain failures in the
  probe scene from other episodes, and structured promotes them. A gate on "any failure in this scene"
  would misfire in 11/15 L3 dev targets, so it was not adopted.
- Lessons as a retriever are a negative result (worse than dense on L3). Grounding lowers their
  retrieval score slightly (0.104 vs 0.125): removing an unverified location also removes words that
  match the query. Grounding is kept because it decides what the LLM is shown as fact.
- No fixed system wins both families; RRF(cascade, dense) is the most balanced at K=all and is the
  `hybrid` used downstream (chosen before and confirmed after the type fix).
- Lesson grounding after the type fix: 505 lessons state a location, 455 kept, 50 dropped (46 of them
  have no correction in their window). Grounding accepts the perceived type or the id's parent name
  (`ShelvingUnit|…___0` is perceived as Cabinet) and normalises to the perceived type.

## Dev generation (30 targets: 15 per family x 7 systems, qwen3.5-9b, K=all), 2026-11-26
Offline plan proxies, bootstrap 95% CIs (wide at n=15). Raw rows: `experiments/results/generation_dev.jsonl`
(pre-fix copy: `experiments/logs/generation_dev_prerescore.jsonl`).

Metric fix after reading the plans (applied to all systems; rescored from the saved plans, no new LLM calls):
the L2 proxy compared ids only, so a bare type (`"Fridge"`) or a malformed id counted as "not the locked
object" even when the locked object was the fridge. Such a target now counts as no success when its type
equals the locked object's type. no_memory L2 success fell 0.867 -> 0.533; other systems moved <= 0.07.
New column `grounded` = final target is an object id perceived in the scene.

| system | L2 success | L2 err | L2 ev. hit | L3 success | L3 err | L3 ev. hit |
|---|---|---|---|---|---|---|
| no_memory | 0.53 [0.27,0.80] | 0.00 | 0.00 | 0.20 [0.00,0.40] | 0.13 | 0.00 |
| oracle | 0.93 [0.80,1.00] | 0.00 | 0.87 | **0.87** [0.67,1.00] | 0.00 | 0.47 |
| bm25 | 0.93 | 0.00 | 0.00 | 0.20 | 0.27 | 0.00 |
| dense | 1.00 | 0.00 | 0.00 | 0.27 | 0.13 | 0.07 |
| structured | 0.93 | 0.07 | 0.27 | 0.40 [0.13,0.67] | 0.13 | 0.00 |
| hybrid | 0.80 | 0.13 | 0.40 | 0.27 | 0.13 | 0.07 |
| hybrid+lessons | 0.93 | 0.07 | 0.33 | 0.20 | 0.00 | 0.13 |

Gold evidence present in the 40-line prompt context (`--dry-run`, `experiments/results/context_coverage_dev.json`):
L2 structured 1.00, hybrid 0.67, bm25/dense 0.00; L3 hybrid 0.47, dense 0.40, bm25 0.13, structured 0.07.

Reading (provisional):
- L2 lenient success saturates as soon as the prompt lists the scene's object ids (any openable other than
  the locked one counts): bm25 and dense never see the failure yet score 0.93-1.00. The proxy does not
  measure use of memory on L2; only `err` and evidence citation do. Report it as a benchmark/proxy limit.
- Showing the failure can hurt on L2: with gold evidence in context success is 0.86 and err 0.11, vs 0.97 and
  0.00 without. Read failures: the 9B model confuses ids that differ in one coordinate
  (`Cabinet|+00.51|+00.35|+00.16` vs `...-00.43`), or reads an older success with the same object as
  permission. A generation-side grounding failure, not a retrieval one.
- L3 has a large retrieval gap: oracle 0.87 vs <= 0.40 for every real system, close to no_memory (0.20).
- Retrieval alone does not close it: when the gold evidence IS in a real system's context, L3 success is
  only 0.35 (n=23), vs 0.87 for the oracle's 15 evidence-only lines; when absent, 0.23 (n=52). The evidence
  is diluted among ~40 lines of distractor context. Err drops to 0.00 when the evidence is present (0.19 absent).
- Lessons in the prompt: no gain in success (L3 0.20); lowest L3 err (0.00) and highest L3 evidence citation
  among real systems (0.13). Not significant at n=15.

## Design changes after dev generation v1 (2026-11-26, before the freeze)
Decided from the v1 failure analysis, not by tuning a score. v1 results kept in `experiments/logs/generation_dev_v1_noalias.jsonl`.
1. **Object handles** (`aliases: true`): current-scene objects are shown as O1..On in the object list,
   memories and lessons; ids from other houses are shown by type only. Plan targets are mapped back to
   simulator ids before scoring. Motivation: the v1 L2 errors came from ids that differ in one coordinate.
2. **Diluted oracle** (`oracle_diluted`): gold evidence placed first, the rest of the 40-line budget filled
   by hybrid's ranking. With the evidence guaranteed in context, `oracle - oracle_diluted` measures the
   use gap (dilution) and `oracle_diluted - hybrid` the retrieval gap at the same budget.
3. **Context budget as a factor** (`hybrid@10`): the same ranking with 10 lines instead of 40.
4. **Paired statistics**: every comparison is paired over the same targets (paired bootstrap CI of the
   difference, exact McNemar p). The planned comparisons are fixed in `configs/generation.yaml` before the test run.
5. **Metrics**: on L2 the headline is `err` and evidence citation. The lenient success saturates and is
   reported as a proxy limitation.
6. **bm25 dropped from generation** (it is still reported in the retrieval tables): retrieval MRR is ~0 at K=all.
7. **Test sample** to weight L3, where the signal is (decided before seeing any test data).

## Dev generation v2 (O-number handles), 2026-11-26
Raw: `experiments/logs/generation_dev_v2_Ohandles.{jsonl,log}`. Sequential, 14.5 s/call.
- Handles fixed the id confusion: hybrid L2 err 0.13 -> 0.00, hybrid L3 success 0.27 -> 0.47.
- Grounded plans make L2 `err` informative: no_memory now hits the locked object 0.13 (v1: 0.00, only
  because it answered with bare types).
- L3 dilution, controlled: oracle 0.73 vs oracle_diluted 0.53 (+0.20 [-0.07,+0.47], n.s.); retrieval gap at a
  fixed budget is small (oracle_diluted - hybrid = +0.07).
- Budget: hybrid@10 is much worse than hybrid@40 (L3 -0.40, p=0.031; L2 -0.33, p=0.062): at 10 lines
  only about 2 retrieved steps fit with their neighbours. Recall dominates dilution in this range.
- Lessons in the prompt: no difference (L3 0.47 vs 0.47).
- L3 success when the gold evidence is in the context 0.57 (n=23), when absent 0.17 (n=52).
- New failure: bare handles lose the type. The planner calls O8 "the Dresser" when it is a SideTable, or
  picks the Dresser (O1) when the habit is its drawer. Oracle L3: 4 changes against v1 (3 lost, 1 gained).
  One v1 "success" was a bare type `Dresser` in a scene with no perceived dresser.
- Change for v3 (the last before the freeze): typed handles (`Drawer_3`, `SideTable_1`). Plus
  `parallel: 4` (measured 17.1 -> 11.0 s/call effective; batched decoding may change replies slightly,
  but they are cached and the same setting is used on test).

## Dev generation v3 (typed handles, the frozen design), 2026-11-26
Raw: `experiments/results/generation_dev.jsonl`, log `experiments/logs/generation_dev.log`. Rescored after
fixing the scorer: an invented handle (`Cabinet_2`, not in the scene) is typed by its prefix.
Parallel calls were reverted: with real ~1.6k-token prompts 4 concurrent calls took a median of 67 s
(25 s/call effective vs 14.5 sequential). The short-prompt benchmark had been misleading.

L3 success across the three dev prompt versions (n=15 each):

| system | v1 raw ids | v2 O-handles | v3 typed handles |
|---|---|---|---|
| no_memory | 0.20 | 0.07 | 0.47 |
| oracle | 0.87 | 0.73 | 0.80 |
| oracle_diluted | - | 0.53 | 0.60 |
| hybrid | 0.27 | 0.47 | 0.47 |
| hybrid@10 | - | 0.07 | 0.27 |
| hybrid+lessons | 0.20 | 0.47 | 0.27 |

Effects that held in every version where they were measured, the hypotheses for the test run:
- H1 a large oracle gap on L3 (oracle >= 0.73, every real system <= 0.47);
- H2 dilution, oracle - oracle_diluted ~ +0.20 (v2, v3);
- H3 a small budget hurts: hybrid@10 < hybrid (-0.40, -0.20);
- H4 lessons in the prompt do not help (0.00, -0.20 vs hybrid).

Unstable: memory vs no_memory on L3 (+0.07, +0.40, 0.00). The no_memory baseline is very
prompt-sensitive: typed handles let common sense pick a matching receptacle type (0.07 -> 0.47). Many
benchmark habits agree with common sense. Planned before the test run: report L3 split into
prior-aligned targets (no_memory succeeds) and prior-conflicting ones (no_memory fails), where memory has to
override the prior. L2 success saturates (no_memory 1.00), so the L2 headline is `err` and evidence citation.

Design frozen after v3. Test: all 188 L3 + 60 sampled L2 targets x 8 systems = 1,984 calls, ~8 h sequential.

## Planned robustness run: second model (registered 2026-11-26, before any test result)
`configs/generation_qwen3-14b.yaml`: qwen/qwen3-14b (MLX 4-bit, local), the same frozen pipeline, L3 test only
(188 targets), 4 systems (no_memory, oracle, oracle_diluted, hybrid) = 752 calls, ~5 h (estimate, to be measured).
It only tests whether H1 (oracle gap) and H2 (dilution) hold beyond qwen3.5-9b. No design change follows from it.
It runs after the main test run (the two models do not fit in 16 GB together). Before it, one call checks
whether `reasoning_effort: none` disables Qwen3 thinking; if not, `user_suffix: " /no_think"` is used. The
choice is recorded here before the run.

## Pending
- Frozen (experiments/FROZEN). Test retrieval + generation launched 2026-11-26 evening.
