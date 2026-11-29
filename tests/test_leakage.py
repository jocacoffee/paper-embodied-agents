"""Leakage tests: the agent-side output must not depend on evaluator-only fields.

Method: poison every evaluator-only field with a sentinel string and check that
(1) the agent-side output is byte-identical to the clean output, and
(2) the sentinel never appears in it.
Runs on every downloaded episode (skips if data is absent).
"""
import copy
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from hem.ingestion.ingest import extract_gold, extract_memory, extract_probe, iter_episodes, object_type

RAW = Path(__file__).resolve().parents[1] / "data/raw/emembench"
SENTINEL = "LEAK_SENTINEL_7f3a"


def poison(ep: dict) -> dict:
    ep = copy.deepcopy(ep)
    for k in ("episode_name", "description"):
        ep[k] = SENTINEL
    ep["hidden_rules"] = [{"description": SENTINEL, "condition": {"object_id": SENTINEL}}]
    ep["memory_cues"] = [{"description": SENTINEL}]
    ep["scene_metadata"] = {"x": SENTINEL}
    for s in ep["sessions"]:
        s["session_name"] = SENTINEL
        s["context_trajectory"]["description"] = SENTINEL
        for st in s["context_trajectory"]["steps"]:
            st["feedback"]["event_memory_tag"] = SENTINEL
            st["memory_cue_exposed"] = SENTINEL
        if s.get("micro_probe"):
            mp = s["micro_probe"]
            for k in ("context", "expected_actions", "evaluation_hooks", "state_changes", "probe_id"):
                mp[k] = SENTINEL
    if ep.get("macro_probe"):
        mp = ep["macro_probe"]
        for k in ("required_memory_integration", "sub_tasks", "probe_id"):
            mp[k] = SENTINEL
    return ep


def agent_view(ep: dict) -> str:
    mem = [asdict(m) for m in extract_memory(ep)]
    return json.dumps({"memory": mem, "probe": asdict(extract_probe(ep))}, sort_keys=True)


episodes = list(iter_episodes(RAW)) if RAW.exists() else []
DISTRACTORS = RAW.parent / "emembench_distractors"
distractors = list(iter_episodes(DISTRACTORS)) if DISTRACTORS.exists() else []


@pytest.mark.skipif(not episodes, reason="raw data not downloaded")
def test_agent_view_independent_of_evaluator_fields():
    for ep in episodes:
        clean = agent_view(ep)
        poisoned = agent_view(poison(ep))
        assert SENTINEL not in poisoned, ep["episode_id"]
        assert clean == poisoned, ep["episode_id"]


@pytest.mark.skipif(not distractors, reason="distractor data not downloaded")
def test_distractor_memory_independent_of_evaluator_fields():
    # distractors contribute memory only (their probes are never shown)
    for ep in distractors:
        clean = json.dumps([asdict(m) for m in extract_memory(ep)])
        poisoned = json.dumps([asdict(m) for m in extract_memory(poison(ep))])
        assert SENTINEL not in poisoned, ep["episode_id"]
        assert clean == poisoned, ep["episode_id"]


@pytest.mark.skipif(not episodes, reason="raw data not downloaded")
def test_gold_has_evidence_for_every_episode():
    for ep in episodes:
        g = extract_gold(ep)
        assert g.evidence_uids, ep["episode_id"]
        mem_uids = {m.uid for m in extract_memory(ep)}
        assert set(g.evidence_uids) <= mem_uids


def test_object_type():
    assert object_type("Cabinet|+00.65|+00.48|+00.24") == "Cabinet"
    assert object_type("Bathtub|-02.12|-00.09|-03.12|BathtubBasin") == "BathtubBasin"
    assert object_type("TVStand|7|0|0___0") == "TVStand"
    assert object_type(None) is None


def test_perceived_type_resolves_subparts():
    from hem.ingestion.ingest import resolve_type

    tmap = {("ProcTHOR-1", "Dresser|2|1___0"): "Drawer"}
    assert resolve_type("ProcTHOR-1", "Dresser|2|1___0", tmap) == "Drawer"
    assert resolve_type("ProcTHOR-2", "Dresser|2|1___0", tmap) == "Dresser"  # ids repeat across houses
    assert resolve_type("ProcTHOR-1", None, tmap) is None
