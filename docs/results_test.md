# Test results — qwen3.5-9b, frozen design (run finished 2026-11-27 08:2x)

Source: `experiments/results/generation_test.jsonl` (1984 rows = 248 targets x 8 systems),
log `experiments/logs/generation_test.log`, paired stats `experiments/results/paired_test_report.json`.
L2 = 60 sampled interaction_experience targets; L3 = all 188 experience_generalization test targets.
Holm correction across 6 comparisons x {success, err} x 2 families = 24 tests.

## L3 (experience_generalization), success
| system | success | err | evidence_in_ctx-conditioned |
|---|---|---|---|
| no_memory | 0.144 | 0.106 | - |
| oracle | 0.851 | 0.005 | - |
| oracle_diluted | 0.383 | 0.085 | gold always in ctx |
| structured | 0.133 | 0.117 | |
| dense | 0.154 | 0.144 | in ctx 0.467 (n=15) / not 0.127 (n=173) |
| hybrid | 0.154 | 0.101 | in ctx 0.600 (n=20) / not 0.101 (n=168) |
| hybrid@10 | 0.138 | 0.170 | |
| hybrid+lessons | 0.170 | 0.144 | |

## Pre-registered hypotheses
- **H1 (oracle gap) — confirmed.** oracle 0.851 vs no_memory 0.144.
- **H2 (dilution) — confirmed, larger than expected.** oracle − oracle_diluted = +0.468 [0.39, 0.54], McNemar 89/1, p_holm < 0.001 (expected ≈ +0.20). Also oracle_diluted − hybrid = +0.229 [0.16, 0.30], p_holm < 0.001.
- **H3 (hybrid@10 < hybrid) — not confirmed on success** (−0.016, n.s.); err rises +0.069 (raw p = 0.019, p_holm = 0.40).
- **H4 (lessons don't help) — consistent:** +0.016 [−0.03, 0.06], n.s.
- hybrid − no_memory: +0.011 [−0.05, 0.07], n.s. Retrieved memory does not help end to end, because gold evidence reaches the context for only 20/188 targets.

## Prior-aligned vs prior-conflicting (defined by no_memory success)
| subset | n | no_memory | oracle | oracle_diluted | hybrid |
|---|---|---|---|---|---|
| prior-aligned | 27 | 1.000 | 1.000 | 0.593 | 0.407 |
| prior-conflicting | 161 | 0.000 | 0.826 | 0.348 | 0.112 |

When the prior is already right, noisy memory hurts (1.00 → 0.41). When the prior is wrong, memory is the only path to success, but only if the evidence is retrieved and is not drowned out.

## L2 (interaction_experience)
Saturated: success 0.82–0.92 for all systems. No comparison survives Holm. hybrid+lessons and structured lower err by −0.067 (raw p = 0.125). Report as non-discriminative under this proxy.

## Dev → test
On dev, no_memory L3 was 0.47 (n = 15); on test it is 0.144 (n = 188). Treat the small dev split as noisy. The conclusions rest on test.

## Second-model run (qwen/qwen3-14b) — setup
Thinking check (1 call each, 2026-11-27): `reasoning_effort: none` → 0 reasoning tokens, clean answer;
`/no_think` suffix → 1 reasoning token (empty think block). Chosen: `reasoning_effort: none`, the same control as the 9B runs; no user_suffix.
Context length 32768, same as the 9B. Run started 2026-11-27, approved by the user in chat.

## Second-model run (qwen/qwen3-14b) — results (finished 2026-11-27 14:34)
L3 test, n=188, 4 systems, 752 calls (~116 s/target). Holm over the 3x2 tests of this run.

| system | success | err | cites gold |
|---|---|---|---|
| no_memory | 0.165 | 0.074 | 0.000 |
| oracle | 0.888 | 0.027 | 0.351 |
| oracle_diluted | 0.362 | 0.085 | 0.138 |
| hybrid | 0.133 | 0.128 | 0.011 |

Paired (success): oracle − oracle_diluted +0.527 [0.45,0.60], 101/2, p_holm<0.001 (H1 replicates);
oracle_diluted − hybrid +0.229 [0.16,0.29], 46/3, p_holm<0.001 (H2 replicates);
hybrid − no_memory −0.032 [−0.10,0.03], p_holm=0.42 (n.s., as with 9B).

Prior split (14B's own no_memory): aligned n=31 → oracle 1.00, oracle_diluted 0.581, hybrid 0.290;
conflicting n=157 → oracle 0.866, oracle_diluted 0.318, hybrid 0.102. Aligned sets overlap with 9B on only 13 probes.
Hybrid with gold evidence in context (same 20 probes): 6/20 success (9B: 12/20); without: 19/168.
Gate bounds: max(nm,hybrid) 0.250, max(nm,oracle_diluted) 0.431, max(nm,oracle) 0.888.
oracle_diluted cites gold in 5.8% of failures vs 27.9% of successes.
Cross-model per-probe agreement: no_memory 0.83, oracle 0.87, oracle_diluted 0.71, hybrid 0.89.

## Placebo control (random filler), post hoc — results (2026-11-28)
Not pre-registered: decided on 2026-11-27 after the test results, to answer two likely reviewer objections.
Config `configs/generation_placebo.yaml`, results `experiments/results/generation_test_placebo.jsonl`,
log `experiments/logs/generation_test_placebo.log`. qwen3.5-9b, L3 test, 188 probes. Filler = steps drawn
uniformly from other episodes of the same lifelong store (target episode excluded), same neighbour
expansion and 40-line budget. no_memory / oracle / oracle_diluted were served from the LLM cache (identical
prompts), so they equal the main run exactly. 376 new calls, ~42 s/target.

| system | success | err |
|---|---|---|
| no_memory | 0.144 [0.10, 0.19] | 0.106 |
| oracle | 0.851 [0.80, 0.90] | 0.005 |
| oracle_random | 0.569 [0.50, 0.64] | 0.048 |
| oracle_diluted | 0.383 [0.31, 0.45] | 0.085 |
| random | 0.128 [0.08, 0.18] | 0.197 |

Paired (Holm over the 3 x 2 tests of this run):
- oracle − oracle_random success +0.28 [0.21, 0.35], 55/2, p_holm < 0.001 (length / irrelevant context)
- oracle_random − oracle_diluted success +0.19 [0.11, 0.27], 47/12, p_holm < 0.001 (plausible filler content)
- random − no_memory success −0.02 [−0.06, 0.03], 10/13, n.s.; err +0.09 [0.04, 0.14], 20/3, p_holm = 0.002

Prior split (no_memory succeeds, n=27 / fails, n=161): random 0.52 [0.33, 0.70] / 0.06 [0.02, 0.10];
oracle_random 0.85 [0.70, 0.96] / 0.52 [0.45, 0.60]. Compare hybrid 0.41 / 0.11.
Reading: the dilution effect splits into ~0.28 from length and ~0.19 from plausible content. Most of the
prior-aligned drop (1.00 -> 0.52) also happens with irrelevant context, so it is largely non-specific;
retrieved content adds only ~0.11 more there (not tested, n=27).

## API planners (post hoc): Claude Sonnet 5.5 (thinking off / on) and Gemini 3.1 Pro preview — results (2026-11-28)
Not pre-registered: chosen after the test results to test whether the effects hold for frontier models and
whether reasoning helps. Same frozen pipeline and prompt, L3 test (188), 5 systems (no_memory, oracle,
oracle_diluted, hybrid, random). Sent through the batch APIs (50% price); replies cached, so scoring and
pairing are exact. Configs `configs/generation_api_{sonnet55_off,sonnet55_on,gemini31pro}.yaml`, batch ids
in `experiments/batches/*.json`, results `experiments/results/generation_test_{tag}.jsonl`.
- Sonnet 5.5 off: `thinking: between_tools`, effort high. On: adaptive thinking, effort high, max_tokens 16000.
- Gemini: `gemini-3.1-pro-preview` (preview; thinking cannot be disabled on Pro; default level), max output 16000.
- No temperature control (not accepted by current Claude models; Gemini 3 default).
- Cost (batch): Sonnet 2 runs ≈ US$6.46 (3.58M input, 0.58M output tokens); Gemini ≈ US$7.5
  (1.16M input, 0.16M output + 0.89M thinking tokens). Smoke tests on 1 dev probe: a few cents.

| system | Sonnet off | Sonnet on | Gemini 3.1 Pro |
|---|---|---|---|
| no_memory | 0.229 | 0.229 | 0.202 |
| oracle | 0.899 | 0.894 | 0.915 |
| oracle_diluted | 0.521 | 0.548 | 0.495 |
| hybrid | 0.186 | 0.170 | 0.202 |
| random | 0.213 | 0.197 | 0.165 |

Paired (Holm over the 3 x 2 tests of each run):
- oracle − diluted: +0.38 [0.30, 0.45] 74/3 | +0.35 [0.27, 0.42] 69/4 | +0.42 [0.35, 0.49] 81/2 (all p_holm < 0.001)
- diluted − hybrid: +0.34 [0.27, 0.41] 66/3 | +0.38 [0.31, 0.45] 72/1 | +0.29 [0.22, 0.36] 58/3 (all < 0.001)
- hybrid − no_memory: −0.04 [−0.11, 0.03] | −0.06 [−0.13, 0.01] | +0.00 [−0.07, 0.07] (n.s.)
- random − no_memory: −0.02 | −0.03 | −0.04 (CIs include 0)

Prior-aligned probes (no_memory succeeds): Sonnet off n=43: random 0.63 [0.49, 0.77], hybrid 0.40 [0.26, 0.53],
diluted 0.77; Sonnet on n=43: 0.60 / 0.37 / 0.77; Gemini n=38: random 0.47 [0.32, 0.63], hybrid 0.39 [0.24, 0.55],
diluted 0.68. Gate bounds (hybrid / diluted / oracle): 0.32/0.57/0.90; 0.31/0.60/0.89; 0.32/0.56/0.91.
Hybrid with gold in context (same 20 probes): 11/20, 9/20, 10/20 (9B: 12/20; 14B: 6/20).
Citations: Gemini cites gold evidence in only 0.32 of oracle probes despite 0.92 success; citation-based
analyses are kept to the Qwen runs.
Reading: both main effects replicate on two frontier models from two vendors; reasoning (Sonnet on vs off)
changes dilution by +0.03 only. The use gap is no longer ~2x the retrieval gap (roughly equal), but it is
at least as large in every planner. Memory never beats no_memory end to end.

## Third open family (post hoc): Ministral 3 8B Instruct 2512 — results (2026-11-28)
Not pre-registered: added 2026-11-28 after the test results. `configs/generation_ministral3-8b.yaml`
(Q4_K_M GGUF, LM Studio, no thinking mode, temperature 0), results
`experiments/results/generation_test_ministral3-8b.jsonl`, log `experiments/logs/generation_test_ministral3-8b.log`.
L3 test, 188 probes, 5 systems, 940 local calls (~82 s/probe). 0 unparsed replies (after the `//`-comment
fallback in `parse_json`).

| system | success | err | ev. cited |
|---|---|---|---|
| no_memory | 0.176 [0.12, 0.23] | 0.138 | 0.00 |
| oracle | 0.840 [0.79, 0.89] | 0.021 | 0.72 |
| oracle_diluted | 0.473 [0.40, 0.54] | 0.059 | 0.32 |
| hybrid | 0.181 [0.13, 0.24] | 0.117 | 0.05 |
| random | 0.170 [0.12, 0.22] | 0.170 | 0.00 |

Paired (Holm over the 3 x 2 tests of this run):
- use gap oracle − oracle_diluted success +0.37 [0.29, 0.44], 72/3, p_holm < 0.001
- retrieval gap oracle_diluted − hybrid success +0.29 [0.22, 0.36], 58/3, p_holm < 0.001 (err −0.06, p_holm = 0.03)
- hybrid − no_memory success +0.01 [−0.05, 0.06], 13/12, n.s.
- random − no_memory (unadjusted): success −0.01 [−0.05, 0.04], 9/10; err +0.03 [−0.02, 0.09], 18/12, p = 0.36

Prior split: aligned n = 33 (10 shared with the 9B model's 27) / conflicting 155.
Aligned: oracle 0.97, oracle_diluted 0.76 [0.61, 0.88], hybrid 0.64 [0.45, 0.79], random 0.70 [0.55, 0.85].
Conflicting: oracle 0.81, oracle_diluted 0.41, hybrid 0.08, random 0.06.
Gate bounds: hybrid 0.245, oracle_diluted 0.516, oracle 0.846. Hybrid with gold in context: 9 of 20.
Citations in oracle_diluted: gold cited in 15% of failures vs 51% of successes (9B: 6% vs 43%).
Reading: main effects replicate (both gaps large and significant, hybrid = no_memory). Ministral uses diluted
evidence better than the Qwen models (0.47 vs 0.36–0.38); its use gap is 1.3x the retrieval gap (Qwen ~2x).
The prior effect is weaker than for every other planner (aligned hybrid 0.64, random 0.70 vs 0.29–0.41 / 0.47–0.63).
Note (pre-existing, found now): for Sonnet with thinking the retrieval gap (0.38) slightly exceeds the use gap
(0.35), so "use gap at least as large for every planner" is wrong for that run; text corrected to "comparable or larger".

## Random control for Qwen3-14B (post hoc) — results (2026-11-28)
Not pre-registered. `configs/generation_qwen3-14b_random.yaml` = the pre-registered 14B run + `random`
(results `experiments/results/generation_test_qwen3-14b-random.jsonl`). The four original systems were served from
the cache and are identical to `generation_test_qwen3-14b.jsonl` (752/752 checked). 188 new calls; the run was
interrupted twice by macOS kernel panics (IOGPUMemory, GPU memory pressure with the 8.3 GB model on 16 GB) at
35/188 and 115/188 and resumed from the cache (logs `.part1`, `.part2`); finished 21:26 with LM Studio parallel 1.
- random success 0.181 [0.13, 0.24], err 0.144
- random − no_memory: success +0.02 [−0.04, 0.07], 18/15, n.s.; err +0.07 [0.03, 0.12], 17/4, p_holm = 0.043 (Holm over 4 x 2)
- Prior-aligned (n = 31): random 0.52 [0.35, 0.68], hybrid 0.29 [0.13, 0.45], oracle_diluted 0.58 → retrieved
  content costs a further 0.23 beyond any context (as for Sonnet). Conflicting (155+2): random 0.12, hybrid 0.10.

## Targets outside the probe scene (post hoc, 2026-11-29)

Found during human annotation: the proxy counts a plan as successful even when its final target is not an
object perceived in the probe scene (e.g. a `Dresser` copied from a remembered episode). The code already
stored this as `grounded`; it was not used in the tables. The paper's L2 definition wrongly said the
container must exist in the scene; text corrected to match the code.

- L3 test: in 61/188 probes no object of the preferred type is perceived in the probe scene.
- L2 (9B, n=60), success requiring a perceived target: no_memory 0.77, oracle 0.80, oracle_diluted 0.82,
  structured 0.83, dense 0.82, hybrid 0.82, hybrid@10 0.70, hybrid+lessons 0.68 (lenient: 0.82–0.92).
- L3, success requiring a perceived target (paired bootstrap 10k, seed 0):

| planner | no_memory | oracle | diluted | hybrid | use gap O−D | retrieval gap D−H |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | 0.10 | 0.45 | 0.23 | 0.09 | 0.22 [0.16, 0.29] | 0.14 [0.09, 0.20] |
| Qwen3-14B | 0.15 | 0.59 | 0.28 | 0.09 | 0.31 [0.25, 0.38] | 0.19 [0.13, 0.24] |
| Ministral 3 8B | 0.17 | 0.56 | 0.35 | 0.14 | 0.21 [0.15, 0.28] | 0.20 [0.14, 0.27] |
| Sonnet 5.5 off | 0.18 | 0.57 | 0.34 | 0.14 | 0.23 [0.17, 0.30] | 0.20 [0.14, 0.26] |
| Sonnet 5.5 on | 0.18 | 0.57 | 0.35 | 0.13 | 0.22 [0.16, 0.29] | 0.22 [0.16, 0.28] |
| Gemini 3.1 Pro | 0.16 | 0.58 | 0.31 | 0.14 | 0.27 [0.20, 0.34] | 0.18 [0.12, 0.24] |

Conclusions unchanged in direction: both gaps positive for all planners, use gap ≥ retrieval gap; the Qwen
ratio drops from ~2 to ~1.6. Reported in §8 of the paper as post hoc.

### Recheck of secondary analyses with perceived targets (post hoc, 2026-11-29)

Lenient scoring reproduces the paper's numbers exactly (sanity check). Perceived-target scoring:

| planner | aligned n | hybrid | random | random−hybrid (95% CI) | G(hybrid) | G(diluted) |
|---|---|---|---|---|---|---|
| 9B | 19 | 0.42 | 0.63 | +0.21 [0.00, 0.42] | 0.149 | 0.277 |
| 14B | 28 | 0.29 | 0.57 | +0.29 [0.04, 0.54] | 0.197 | 0.335 |
| Ministral | 31 | 0.58 | 0.68 | +0.10 [−0.13, 0.32] | 0.213 | 0.388 |
| Sonnet off | 33 | 0.45 | 0.73 | +0.27 [0.06, 0.48] | 0.239 | 0.394 |
| Sonnet on | 33 | 0.39 | 0.67 | +0.27 [0.00, 0.52] | 0.239 | 0.404 |
| Gemini | 30 | 0.33 | 0.47 | +0.13 [−0.10, 0.37] | 0.245 | 0.372 |

- random − no_memory over all probes: n.s. for every planner (unchanged).
- 9B decomposition: Δ_len (O−OR) +0.10 [0.05, 0.15], exact McNemar p=0.00016; Δ_content (OR−D) +0.12
  [0.06, 0.19], p=0.00019. Lenient was 0.28 / 0.19 (60/40); now about equal. **Claim changed.**
- 9B hybrid with gold in context: 0.30 (6/20), without 0.07 (lenient 0.60 / 0.10).
- 9B G(oracle) 0.47; gate ordering G(hybrid) < G(diluted) < G(oracle) holds.
- L2 ungrounded successes under hybrid@10 / hybrid+lessons are mostly bare types (Safe 4–5, Drawer,
  Cabinet): lessons and longer context push the planner to name generic container types not in the scene.

### Perceived-target scoring, final definition (supersedes the two strict tables above)

The strict version above only accepted exact object ids, so a bare type like `DiningTable` failed even when
the scene has exactly one DiningTable. Final definition (matches the human annotation criterion): the final
target is an object id perceived in the probe scene, or a bare type with exactly one instance there.
Script: scripts/posthoc_perceived_targets.py (paired bootstrap 10k, seed 0).

| planner | no_mem | oracle | diluted | hybrid | use gap | retrieval gap | G(H) / G(D) | aligned n: hybrid → random |
|---|---|---|---|---|---|---|---|---|
| 9B | 0.10 | 0.58 | 0.26 | 0.12 | 0.32 [0.26, 0.39] | 0.14 [0.08, 0.20] | 0.17 / 0.30 | 19: 0.47 → 0.63 |
| 14B | 0.15 | 0.62 | 0.28 | 0.09 | 0.34 [0.27, 0.40] | 0.19 [0.14, 0.25] | 0.20 / 0.34 | 28: 0.29 → 0.57 |
| Ministral | 0.16 | 0.60 | 0.36 | 0.14 | 0.23 [0.17, 0.30] | 0.22 [0.15, 0.28] | 0.21 / 0.40 | 31: 0.58 → 0.68 |
| Sonnet off | 0.18 | 0.63 | 0.36 | 0.14 | 0.28 [0.21, 0.35] | 0.21 [0.15, 0.28] | 0.24 / 0.41 | 33: 0.45 → 0.73 |
| Sonnet on | 0.18 | 0.64 | 0.38 | 0.13 | 0.26 [0.19, 0.33] | 0.24 [0.18, 0.31] | 0.24 / 0.43 | 33: 0.39 → 0.67 |
| Gemini | 0.16 | 0.64 | 0.33 | 0.14 | 0.31 [0.24, 0.38] | 0.19 [0.13, 0.26] | 0.24 / 0.39 | 30: 0.33 → 0.47 |

- 9B decomposition: Δ_len 0.17 [0.11, 0.23], Δ_content 0.15 [0.09, 0.22] (≈ equal; lenient was 60/40).
- random − no_memory overall: n.s. for all planners.
- L2 (9B): 0.75–0.87 across systems.
- Qwen use/retrieval ratio: 2.3 (9B), 1.8 (14B), i.e. still about twice. The "1.6 times" sentence written
  from the strict version was an artefact and has been removed from the paper.
- Of the 61 L3 test probes without the preferred type in the perceived list, 38 have an empty list: the
  probe scene appears in no stored episode, so the planner gets no scene objects at all (stated in §3).

## Human annotation (test, 64 items, 9B runs, single annotator = author, blind to system)

- Success proxy vs human: lenient 58/64 (acc 0.906, κ 0.81; L2 0.875, L3 0.938); perceived-target
  scoring 59/64 (κ 0.84; L3 0.969). No 'incerto' labels.
- Disagreements (perceived scoring): a025, a045, a049 = proxy 1 / human 0: bare Dresser/Safe that the
  benchmark records in the scene (object_types.json) but that was not in the planner's object list
  (scene_objects() only lists objects seen in stored steps of that scene); the annotator saw that list.
  a020, a062 = proxy 0 / human 1.
- Explanations (56 memory-based): supported sim/parcial/não 18/30/8; unsupported fact 29/56.
  Gold cited (evidence_hit=1, n=10): sim 8/10, unsupported 3/10. Not cited (n=46): sim 10/46, unsupported 26/46.
- Labels by date: 6 on 11-27, 9 on 11-28, 49 on 11-29. Criteria were refined during labeling (target must be
  in the list; bare type ok if unique; general knowledge not counted as invention). The annotator discussed
  ~15 borderline items with an AI assistant (Claude), which never saw or revealed the system identity.
- Paper: §8 "Human check" paragraph + Appendix C (Table per system). Scores: experiments/annotation/test/scores.json.
- Annotator confirmed (2026-11-29) that the 15 items labeled before the criteria were fixed were rechecked.
  Their timestamps did not change (no label edits saved); all 7 early "sim" success labels have the target
  in the shown object list, so they already satisfy the final criterion. Paper says "earlier items rechecked".

## Symbolic execution of the saved plans (post hoc, 2026-11-30, after submission)

`src/hem/evaluation/symbolic_exec.py`, `scripts/run_symbolic_exec.py`, tests in `tests/test_symbolic_exec.py`;
output `experiments/results/symbolic_exec_test.json`. No LLM calls.

Why symbolic: physical execution in AI2-THOR 5.0 (macOS, Rosetta) was tried first. Object ids match the
benchmark exactly, but the benchmark's own gold placement can be physically impossible (FloorPlan409: the
SoapBottle, 0.27 m tall, does not fit any drawer, including the gold one), so the benchmark's semantics are
symbolic. The executor checks preconditions step by step, open-loop (stops at the first failure): target in
the scene (id, or a type with one instance), Open only on openable and not-locked objects, PutObject only while
holding the task object and into an opened container. Navigate to a room name is a no-op (lenient) or a failure
(strict); strict also requires a Navigate to the object before acting on it. The robot starts holding the task
object, as the prompt assumes.

L3 test, executed success (lenient), paired bootstrap 10k, seed 0:

| planner | oracle | diluted | hybrid | use gap | retrieval gap |
|---|---|---|---|---|---|
| Qwen3.5-9B | 0.53 | 0.22 | 0.11 | 0.31 [0.24, 0.37] | 0.11 [0.06, 0.17] |
| Qwen3-14B | 0.54 | 0.23 | 0.07 | 0.31 [0.24, 0.38] | 0.16 [0.11, 0.21] |
| Ministral 3 8B | 0.53 | 0.32 | 0.14 | 0.21 [0.15, 0.28] | 0.18 [0.12, 0.24] |
| Sonnet 5.5 off | 0.54 | 0.29 | 0.12 | 0.26 [0.19, 0.32] | 0.17 [0.11, 0.23] |
| Sonnet 5.5 on | 0.56 | 0.32 | 0.12 | 0.24 [0.18, 0.30] | 0.21 [0.15, 0.27] |
| Gemini 3.1 Pro | 0.57 | 0.27 | 0.11 | 0.30 [0.23, 0.37] | 0.16 [0.11, 0.23] |

- Main claims hold: use gap positive for every planner and at least as large as the retrieval gap.
- 9B decomposition: length 0.17 [0.12, 0.23], content 0.14 [0.08, 0.20] (about equal, as with perceived targets).
- Prior effect: on prior-aligned probes random context still beats retrieved context for every planner
  (+0.06 to +0.41), but with the smaller aligned sets (n = 17–28) only Sonnet off has a CI above 0. Weaker
  evidence than under the proxy.
- Why the proxy over-counts: mostly a target type absent from the scene (e.g. oracle 9B: 47 of 160 proxy
  successes), then putting into a container never opened (13).
- L2 (9B, n=60): executed 0.73–0.85 lenient (proxy 0.82–0.92); strict drops no_memory to 0.12 because its plans
  start with "Navigate Bathroom/Bedroom".
- Agreement with the human labels (64 items): proxy 58/64 (kappa 0.81), executed 59/64 (0.84), strict 56/64
  (0.75). The lenient executor matches the human judgement best.
- Added to the paper on 2026-11-29 as Appendix D (table + Figure 5), one pointer sentence in Limitations.

## One Holm correction over all L3 tests (post hoc, 2026-11-30; paper Appendix E)

52 exact McNemar tests (6 planners; oracle, oracle_diluted, hybrid, no_memory, random, oracle_random;
success and err), pre-registered and post hoc together, one Holm correction:
- every use gap (O−D) and retrieval gap (D−H) on success: p_holm < 1e-7;
- 9B length (O−OR) 1e-12 and content (OR−D) 0.0002;
- hybrid−no_memory and random−no_memory on success: n.s. for every planner;
- err: 9B random−no_memory +0.09, p_holm 0.017 (was 0.002 within its own family); oracle−diluted err
  survives for 9B (0.0023), Sonnet off (0.0012), Sonnet on (0.0044), Gemini (0.014); the 14B random−no_memory
  err increase (0.043 within its family) gives 0.23 here; all other err comparisons n.s.

## Evidence position and dilution curve (post hoc, 9B, L3 test, n=188)

Run after submission; not pre-registered. Gold evidence in the original diluted oracle sits at a random
position (median 0.38). diluted_10 truncates the ~12-line oracle block, so its number is an upper-bound caveat.

| Scoring | no_memory | oracle | diluted_10 | diluted_20 | oracle_diluted | diluted_80 | gold_first | gold_last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| proxy | 0.14 | 0.85 | 0.62 | 0.69 | 0.38 | 0.32 | 0.53 | 0.46 |
| executed | 0.09 | 0.53 | 0.40 | 0.42 | 0.22 | 0.20 | 0.29 | 0.33 |

Holm within each scoring (paired bootstrap, exact McNemar):
- proxy: gold_first - oracle_diluted +0.144 [+0.08,+0.21], p_holm=1.1e-4; gold_last - oracle_diluted +0.074, p_holm=0.12; first vs last +0.069, p_holm=0.26.
- executed: gold_first - oracle_diluted +0.069, p_holm=0.064; gold_last - oracle_diluted +0.106 [+0.06,+0.15], p_holm=2.5e-4; first vs last -0.037, p_holm=0.46.
- Dilution: oracle - diluted_20 +0.165 proxy / +0.112 executed (p_holm<1e-4); diluted_20 - oracle_diluted +0.303 / +0.197 (p_holm<1e-8); oracle_diluted - diluted_80 n.s.

Reading: moving gold to an edge recovers part of the dilution loss, but no consistent first-vs-last effect;
most of the loss comes from the amount of distractor context (sharp drop between 20 and the default size,
flat after). Position explains only a part of the use gap.

## Post hoc: controls asked for in the workshop review (2026-12-19)

Qwen3.5 9B, L3 test, n=188, engine MLX 1.11.0, frozen prompt. Config `generation_review_controls.yaml`, raw replies in
`experiments/results/generation_test_review_controls.jsonl`. Proxy success (executed success in brackets).

| condition | success |
|---|---|
| hybrid, 10 / 20 / 40 / 80 lines | 0.138 / 0.144 / 0.154 / 0.149 (0.101 / 0.112 / 0.112 / 0.090) |
| no_memory, reworded field labels | 0.133 (0.090), against 0.144 (0.090) |
| diluted_own (filler only from the target household) | 0.606 (0.383), against oracle_diluted 0.383 (0.223) |

- **More lines do not help the retriever**: hybrid stays at the no-memory level at every budget.
- **Prior-correct subset (n=27) is unstable**: rewording the field labels, with no memory at all, already loses 8 of the
  27 (kept 0.70) and gains 6 elsewhere. Random lines keep 0.52, hybrid 0.41.
- **Own-household filler**: +0.223 [+0.16, +0.29] over oracle_diluted (45/3), still 0.245 below oracle (48/2). Both
  contexts have 40 lines in all 188 probes. Two confounds: the own-household block sits near the start, and its filler
  more often holds another placement on the preferred type (55 probes against 33). On the 113 probes where neither
  filler does, success is 0.496 against 0.319 (oracle 0.814). Other households also bring competing corrections
  (4.6 corrections per context against 2.5), so the household effect and that of competing corrections are not separated.

### Rerun of position and budget on engine 1.11.0 (replaces the numbers of the 2026-11-30 run in the paper)

The first run used engine 1.15.2 after an automatic update. Same prompts, 940 calls, separate cache.

| Scoring | diluted_10 | diluted_20 | oracle_diluted | diluted_80 | gold_first | gold_last |
|---|---|---|---|---|---|---|
| proxy | 0.638 | 0.676 | 0.383 | 0.314 | 0.527 | 0.473 |
| executed | 0.410 | 0.410 | 0.223 | 0.202 | 0.293 | 0.335 |

- Between versions, 16-29% of replies per condition are identical, success agrees on 97-99% of probes, and no mean moves by more than 0.02.
- Use gap / retrieval gap, proxy: 0.21/0.50 (10 lines), 0.18/0.53 (20), 0.47/0.23 (40), 0.54/0.16 (80); executed: 0.12/0.31, 0.12/0.30,
  0.31/0.11, 0.33/0.11. All p_holm <= 0.0012 (17 comparisons per scoring).
- Changed by the rerun: gold_last - oracle_diluted is now significant under the proxy (+0.09, p_holm=0.017) and gold_first under
  execution (+0.07, p_holm=0.029). First versus last stays n.s.

Scripts: `scripts/posthoc_review_controls.py`, `scripts/posthoc_own_household.py`.
