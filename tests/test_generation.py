"""Generation / semantic-memory tests with a fake LLM (no LM Studio needed)."""
import json
from pathlib import Path

import numpy as np
import pytest

from hem.evaluation.task_metrics import evaluate
from hem.generation import planner
from hem.llm.client import parse_json

DATA = Path(__file__).resolve().parents[1] / "data/processed/memory_steps.jsonl"
needs_data = pytest.mark.skipif(not DATA.exists(), reason="processed data missing")


class FakeLLM:
    chat_model = "fake"

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def chat(self, system, user, max_tokens=0, tag=""):
        self.prompts.append(user)
        return self.reply


# ------------------------------------------------------------------ parse / metrics
def test_parse_json_tolerates_fences_and_think():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json("no json here") is None


L2_GOLD = {
    "family": "interaction_experience", "evidence_uids": ["e#s1#27"], "locked_object": "Cabinet|1",
    "expected_actions": [{"action_type": "PutObject", "target": "Cabinet|2"}], "preferred_target": None,
}
L3_GOLD = {"family": "experience_generalization", "evidence_uids": ["e#s1#5"], "preferred_target": "BathtubBasin",
           "locked_object": None, "expected_actions": []}


def test_l2_err_and_success():
    bad = [{"action": "Open", "target": "Cabinet|1"}, {"action": "PutObject", "target": "Cabinet|1"}]
    good = [{"action": "Open", "target": "Drawer|9"}, {"action": "PutObject", "target": "Drawer|9"}]
    m = evaluate(bad, [], L2_GOLD)
    assert m["err"] == 1 and m["success"] == 0
    m = evaluate(good, ["e#s1#27"], L2_GOLD)
    assert m["err"] == 0 and m["success"] == 1 and m["success_strict"] == 0 and m["evidence_hit"] == 1


def test_l3_type_match_and_err():
    plan = [{"action": "PutObject", "target": "Bathtub|-02.12|-00.09|-03.12|BathtubBasin"}]
    assert evaluate(plan, [], L3_GOLD, {"GarbageCan"})["success"] == 1
    plan = [{"action": "PutObject", "target": "GarbageCan"}]
    m = evaluate(plan, [], L3_GOLD, {"GarbageCan"})
    assert m["success"] == 0 and m["err"] == 1


def test_l3_resolves_subpart_ids_via_perception():
    gold = {**L3_GOLD, "preferred_target": "Drawer"}
    plan = [{"action": "PutObject", "target": "Dresser|2|1___0"}]
    assert evaluate(plan, [], gold)["success"] == 0  # id alone looks like a Dresser
    assert evaluate(plan, [], gold, type_of=lambda o: "Drawer")["success"] == 1


def test_unparseable_plan_is_failure():
    m = evaluate(None, [], L2_GOLD)
    assert not m["parsed"] and m["success"] == 0 and m["err"] == 0


# ------------------------------------------------------------- context / lessons
@needs_data
def test_context_budget_and_citation_mapping():
    from hem.memory.store import Corpus

    c = Corpus.load()
    e = c.targets[0]
    idx = np.arange(*c.ep_ranges[e])
    scores = np.zeros(len(idx))
    scores[10] = 1.0
    ctx = planner.build_context(c, idx, scores, max_lines=5, neighbours=2)
    assert len(ctx.lines) == 5
    assert ctx.line_uids == [c.steps[i]["uid"] for i in idx[8:13]]  # chronological window
    assert planner.cited_uids(["m3", "[m1]", "m99", "x"], ctx) == [ctx.line_uids[2], ctx.line_uids[0]]


@needs_data
def test_lesson_extraction_uses_only_window_and_keeps_provenance(tmp_path, monkeypatch):
    from hem.memory import semantic
    from hem.memory.store import Corpus

    c = Corpus.load()
    i = semantic.failure_events(c)[0]
    fake = FakeLLM(json.dumps({"observed": "Opening the cabinet failed: locked.", "object_types": ["Cabinet"],
                               "failed_target": "Cabinet", "correct_location": None,
                               "general_rule": "Avoid locked containers.", "confidence": "high"}))
    les = semantic.extract_lesson(c, i, fake)
    assert les.parse_ok and les.source_uid == c.steps[i]["uid"] and les.source_uid in les.window_uids
    prompt = fake.prompts[0]
    assert ">>> " + c.texts[i] in prompt
    for k in ("event_memory_tag", "hidden", "memory_cue", "Noise"):  # nothing evaluator-side
        assert k not in prompt

    monkeypatch.setattr(semantic, "LESSONS_PATH", tmp_path / "lessons.jsonl")
    semantic.save_lesson(les)
    r = semantic.SemanticRetriever(c, mode="lexical")
    e = c.steps[i]["episode_id"]
    idx = np.arange(*c.ep_ranges[e])
    from hem.retrieval.retrievers import Query

    s = r.score(Query("put it in a locked cabinet", "x"), idx)
    assert np.argmax(s) == list(idx).index(i)  # lesson score projected onto its source step
    # lesson from a step NOT in memory must not contribute
    other = np.arange(*c.ep_ranges[c.targets[-1]])
    assert np.all(r.score(Query("cabinet", "x"), other) < s.max())


# ------------------------------------------------------------------ aliases / paired stats (2026-11-26)
class _TypeCorpus:
    def type_of(self, scene, o):
        return o.split("|")[0] if o else None


def test_aliases_rewrite_current_scene_and_strip_other_houses():
    al = planner.Aliases(_TypeCorpus(), "S1", ["Cabinet|+00.51|+00.35|+00.16"])
    here = al.rewrite("[Kitchen S1] Open Cabinet <Cabinet|+00.51|+00.35|-00.43> -> FAILED: Locked", "S1")
    assert here == "[Kitchen S1] Open Cabinet <Cabinet_2> -> FAILED: Locked"   # near-identical id gets its own handle
    other = al.rewrite("[Kitchen S2] Open Fridge <Fridge|2|1> -> OK: Opened Fridge|2|1", "S2")
    assert "|" not in other and other.endswith("Opened Fridge")
    plan = planner.resolve_plan([{"action": "PutObject", "target": "cabinet_1"}, {"action": "Open", "target": "Drawer"}], al)
    assert plan[0]["target"] == "Cabinet|+00.51|+00.35|+00.16" and plan[1]["target"] == "Drawer"


def test_l2_bare_type_of_locked_object_is_not_success():
    m = evaluate([{"action": "PutObject", "target": "Cabinet"}], [], L2_GOLD, None, None, lambda o: "|" in o)
    assert m["success"] == 0 and m["grounded"] == 0
    m = evaluate([{"action": "PutObject", "target": "Drawer"}], [], L2_GOLD, None, None, lambda o: "|" in o)
    assert m["success"] == 1


def test_mcnemar_and_paired():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rg", Path(__file__).resolve().parents[1] / "scripts/run_generation.py")
    rg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rg)
    assert rg.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert rg.mcnemar_exact(0, 0) == 1.0 and abs(rg.mcnemar_exact(0, 6) - 0.03125) < 1e-9
    rows = [{"episode_id": str(i), "family": "f", "system": s, "success": v}
            for i in range(4) for s, v in (("a", 1.0), ("b", float(i % 2)))]
    r = rg.paired(rows, "a", "b", "f", "success")
    assert r["n"] == 4 and r["diff"] == 0.5 and r["a_only"] == 2 and r["b_only"] == 0


def test_invented_handle_scored_by_type_prefix():
    gold = {**L3_GOLD, "preferred_target": "Cabinet"}
    assert evaluate([{"action": "PutObject", "target": "Cabinet_2"}], [], gold)["success"] == 1


def test_place_block_moves_only_the_block():
    ctx = planner.Context(lines=["a", "G1", "b", "G2", "c"], line_uids=["a", "g1", "b", "g2", "c"],
                          line_scenes=["s"] * 5)
    flag = [False, True, False, True, False]
    first = planner.place_block(ctx, flag, "first")
    last = planner.place_block(ctx, flag, "last")
    assert first.lines == ["G1", "G2", "a", "b", "c"] and last.lines == ["a", "b", "c", "G1", "G2"]
    assert sorted(first.line_uids) == sorted(ctx.line_uids) and len(last.line_scenes) == 5
    with pytest.raises(ValueError):
        planner.place_block(ctx, flag, "middle")


def test_paraphrase_changes_labels_only():
    ctx = planner.Context(lines=[], line_uids=[])
    base = planner.render_prompt("Store this Cup.", "Kitchen", ["Cabinet_1"], ctx, aliases=True)
    new = planner.paraphrase_prompt(base)
    assert new != base and "Store this Cup." in new and "Cabinet_1" in new and "(no memories)" in new
    assert new[new.index('"plan"'):] == base[base.index('"plan"'):]


def test_own_household_scores_exclude_other_households():
    import numpy as np
    s = planner.own_household_scores(np.array([-1.0, 5.0, 2.0, 0.5]), np.array([0.0, 0.0, 0.0, 1.0]),
                                     np.array([True, False, True, True]))
    assert s[1] == 0 and (s[[0, 2, 3]] > 0).all()
    assert list(np.argsort(-s)) == [3, 2, 0, 1]
