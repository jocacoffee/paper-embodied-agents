# EmbodiedMemory-Bench — Dataset Analysis

Inspected 2026-11-25. Only metadata, manifests and **2 episode JSONs** were downloaded (no images).
Sources: <https://huggingface.co/datasets/lzLiang/EmbodiedMemoryBench> (README, metadata.json,
verification_report.json, manifests/*), paper arXiv:2609.28236 (abstract only so far).

Legend: **[V]** verified by inspection · **[A]** assumption · **[R]** recommendation · **[?]** open question

## 1. Organization [V]

| Item | Value |
|---|---|
| Episodes | 2,554, single split `all` (no train/val/test) |
| Families (dir / manifest id) | passive_observation / `l2_passive` 1,036 · dynamic_tracking / `l2_dynamic` 1,052 · interaction_experience / `l2_interaction` 263 · experience_generalization / `l3_owner_habit` 203 |
| Scenes | AI2-THOR FloorPlans + ProcTHOR test houses |
| Per-episode files | `<episode>.json` + `context/obs_NNN.png` (one RGB frame per step) |
| Size | repo ≈ 46.9 GB; 203,272 media files (≈ 80 PNG/episode). Sample failure episode: 88 PNG, 28.7 MB; JSON ≈ 0.4–0.54 MB |
| License | CC BY-NC 4.0 (AI2-THOR/ProcTHOR assets under upstream terms) |
| Language | all NL fields translated to English (validation report: 0 Chinese chars) |
| Official metrics | Success Rate (SR↑), Error Recurrence Rate (ERR↓), per family + equal-family macro avg |
| Official eval code | **not released** ("will accompany the public code release"); modes `full_context`, `emem` |

## 2. Episode schema [V]

```
episode_id, episode_name, description, difficulty, scene_metadata
hidden_rules[]      rule_id, description, rule_type, condition{object_id|objectType, action, preferred_target}, effect, related_sessions
memory_cues[]       cue_id, cue_type, description, planted_in_session, planted_at_step (-1 in L3), object_id, tested_in_probe
sessions[]          session_id, session_name, scene, room_type,
  context_trajectory  description, total_steps, steps[]:
     step_id, image_path, visible_objects[{object_id, object_type, position, distance, in_view_center}],
     agent_state{position, rotation_y, camera_horizon, holding},
     action{action_type, target, instrument, natural_language},
     feedback{success, message, event_memory_tag},
     memory_cue_exposed
  micro_probe (L2)  probe_id, instruction, context, scene, expected_actions[], optimal_steps, max_steps,
                    evaluation_hooks{success_condition, rar_triggers[], err_triggers[]}, state_changes
macro_probe (L3)    probe_id, instruction, scene, required_memory_integration[], sub_tasks[{expected_actions, evaluation_hooks}]
```

Example L2 failure episode: session 1 (Kitchen, 29 steps) contains `Open(Cabinet…)` →
`feedback.success=false, message="Action Failed: Locked…"` at step 27; session 2 is 59 distractor steps
in another scene; probe: *"Hide the CreditCard … in an openable container in Kitchen"*; ERR trigger =
re-opening the locked cabinet.

Example L3 episode: sessions 1–2 contain placements corrected by a human (preference violations);
sessions 3–4 are distractors; macro probe in a **new scene**: *"store this ScrubBrush in the location
that best matches this household's implicit habit"*; gold = `preferred_target` object type (BathtubBasin).

## 3. Information partition (leakage control) [V + R]

| Agent may see (observations) | Evaluator only (must be stripped) |
|---|---|
| steps: `action.*`, `feedback.success`, `feedback.message`, `agent_state` | `hidden_rules`, `memory_cues`, `memory_cue_exposed` |
| `visible_objects` (**oracle perception** — must be declared as such) | `feedback.event_memory_tag` (e.g. `failure_locked_container` = label) |
| step images (not used in text-only setting) | `context_trajectory.description` (summarizes the failure!) |
| `session.scene`, `room_type`, step order (time) | `session_name` (contains "failure event", "Noise") |
| probe `instruction`, probe `scene` | `micro_probe.context` (states the answer), `expected_actions`, `evaluation_hooks`, `required_memory_integration`, `success_condition` |
| | episode `description`, `episode_name` (state the test intent) |

[R] Ingestion must whitelist fields (not blacklist), with a unit test asserting none of the right-column
strings reach any memory record or prompt.

## 4. Offline evaluation is feasible for the two families relevant to the project [V + R]

The official SR/ERR need the simulator. But for these two families the evaluator fields allow a
**plan-level offline proxy** (to be reported as a *derived protocol*, never as official SR/ERR):

| Family | Retrieval gold | Offline success proxy | Offline ERR proxy |
|---|---|---|---|
| interaction_experience (263) | step(s) with `feedback.success=false` matching the cue | planned target container ≠ locked one and is an openable container in the required room | plan contains the `err_triggers` action (e.g. `Open(locked)`) |
| experience_generalization (203) | failure/correction steps in `source_sessions` | planned receptacle **type** == `hidden_rules.condition.preferred_target` | plan repeats a previously corrected placement |

This also solves the missing retrieval ground truth: Recall@K / MRR can be computed against the
failure steps, with no manual annotation.

## 5. Key methodological risk: single-episode histories are short [A → must check]

A single episode's text trace (actions + feedback, without `visible_objects`) is likely only a few
thousand tokens. A **full-context baseline** (official mode `full_context`) may then hit the ceiling,
and retrieval would add nothing. [R] Two settings:

1. **Per-episode** (official-like): memory = that episode only; include full-context baseline.
2. **Lifelong memory store** (derived): memory = all sessions of all N episodes in the subset,
   time-ordered as one robot's history; the agent must retrieve the right experience among
   hundreds. This matches the long-term-memory research question; declare it as our setting.

### 5.1 Measured on all 466 episodes [V] (2026-11-25, dataset rev 30fa729)

| | interaction_experience (263) | experience_generalization (203) |
|---|---|---|
| steps / episode (median, range) | 78 (24–102) | 111 (69–153) |
| text history tokens / episode (≈chars/4, median / max) | 1,654 / 2,167 | 2,431 / 3,592 |
| … with visible object ids | 5,308 / 13,246 | 7,527 / 20,052 |
| evidence steps / episode | 1.00 | 2.45 |
| evidence distance from end of history (median steps) | 56 | 78.5 |
| failed steps / episode (median) | 1 (the evidence itself) | 3 (incl. distractor failures) |
| rule text literally in feedback | — | 32 / 203 episodes (easy subset) |

Consequences:
- **Per-episode histories fit trivially in context** (≤ 3.6k tokens). Retrieval cannot help there;
  the per-episode setting is only a sanity/upper-bound check (full-context).
- Total history across 466 episodes ≈ 915k tokens → the **lifelong-store setting is a real retrieval problem**.

### 5.2 Benchmark artifact: lexical shortcut [V]

`action.natural_language` starts with **"Try…"** in **100% of evidence steps (761/761) and 0% of the
41k other steps** ("Try to open Cabinet.", "Try placing SoapBottle casually on GarbageCan").
In L2 the evidence is also the *only* failed step. [R] Render memory text canonically from structured
fields (`action_type`, `target_type`, `success`, `message`) instead of the scripted `natural_language`,
and report the artifact. Otherwise lexical retrieval gets an unrealistic shortcut.

### 5.3 Scene overlap and conflicting worlds [V]

804 distinct scenes; 390 are used by >1 episode. For L2 probes, the probe scene appears in the memory of
1–10 episodes; for L3, 65 probes are in a scene never seen in any memory. L3 episodes are different
"households" with **different habits** → merging all episodes into one history creates contradictions.

[R] Lifelong setting = **target episode + K distractor episodes** (K ∈ {0, 10, 50, 150, all-compatible}),
seeded, with distractors that do **not conflict** with the target (L2: no other episode in the probe scene;
L3: no other episode whose rule involves the same object types). Target placed at a seeded random
position in the timeline. Main figure: metric vs. memory size K, one curve per memory architecture.

### 5.4 Distractor pool [V] (2026-11-25)

300 extra episodes downloaded as **memory-only distractors** (their probes are never used):
150 passive_observation + 150 dynamic_tracking, seed 20261125, stratified by scene source
(16 FloorPlan / 134 ProcTHOR each), JSON only, 88 MB, list in `data/manifests/distractors.paths`.
23,071 steps, ≈ 489k text tokens; 0 "Try…" steps; only failures are 38 "Blocked".

Conflicts: 666 distractor steps successfully `Open` an object id that is locked in some L2 episode, but
ProcTHOR ids (e.g. `Drawer|2|3`) repeat across houses, so id matching over-counts. The correct filter is
**exclude distractors that visit the probe scene**: this leaves ≥ 296/300 compatible distractors for every
target (L2 and L3; for L3 also no distractor places the rule's object types). Leakage test extended to
the distractors (passes).

## 6. Storage / compute [V + A]

- Text-only setting needs **only the JSONs**: 466 episodes (L2-interaction + L3) ≈ 0.2–0.25 GB. No images.
- Local free disk: ~21 GB → fine for JSONs; downloading images for 200 episodes (~3.7 GB est.) possible but not needed.
- Retrieval (BM25 / MiniLM or nomic embeddings / SQLite / NetworkX) over ~40k steps: seconds–minutes on CPU.
- LLM (LM Studio, `qwen/qwen3.5-9b` or `qwen/qwen3-14b` available): [A] ~10–30 s/call on M1 Pro with
  thinking disabled and short JSON outputs → measure before committing.

## 7. Open questions [?]

- Exact SR/ERR formulas and how `rar_triggers` weights enter the score (need paper full text).
- Whether the probe scene's candidate containers can be listed from permitted observations only
  (L2: same scene as session 1 → yes via `visible_objects`; L3: new scene → need candidate set, check).
- Where in L3 the correction appears in the trace (`planted_at_step = -1`) — inspect `feedback.message`.
- Paper full text: does it report a text-only / full_context baseline we can compare with?
