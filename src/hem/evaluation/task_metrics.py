"""Offline, plan-level proxies for the benchmark's task metrics (NOT the official simulator SR/ERR).

interaction_experience (L2):
  err         plan Opens or puts into the locked object (the benchmark's err_trigger)
  success     final PutObject targets an openable container that is not the locked one (lenient). A target
              that is not a known object id of the scene (bare type or malformed id) cannot be told apart from
              the locked instance when it has the locked object's type, so it then counts as no success
  success_strict  final PutObject target == the benchmark's expected container
experience_generalization (L3):
  success     type of final PutObject target == habit's preferred receptacle type
  err         final placement repeats a receptacle type that was corrected earlier in the target episode
evidence (both): did the explanation cite a gold evidence step (directly or via a lesson's source)?
"""
from __future__ import annotations

import re

from hem.generation.planner import OPENABLE
from hem.ingestion.ingest import object_type


def _norm(t: str | None, type_of=None) -> str:
    """Plan target (id or type) -> normalised type; ids resolved via the scene's perceived types."""
    if not t:
        return ""
    t = str(t)
    if "|" not in t:  # unresolved handle the planner invented ("Cabinet_2"): its type is the prefix
        t = re.sub(r"_\d+$", "", t)
    return ((type_of(t) if type_of else None) or object_type(t) or "").replace(" ", "").lower()


def _steps(plan) -> list[tuple[str, str]]:
    out = []
    for s in plan or []:
        if isinstance(s, dict):
            out.append((str(s.get("action", "")).strip(), str(s.get("target", "") or "").strip()))
    return out


def evaluate(plan, cited: list[str], gold: dict, wrong_types: set[str] | None = None, type_of=None,
             is_known=None) -> dict:
    """type_of: optional id -> type resolver for the probe scene (robot perception).
    is_known: optional id -> bool, True if the id is an object perceived in the probe scene."""
    steps = _steps(plan)
    puts = [t for a, t in steps if a.lower() == "putobject"]
    opens = [t for a, t in steps if a.lower() == "open"]
    final = puts[-1] if puts else ""
    gset = set(gold["evidence_uids"])
    m = {
        "parsed": bool(steps),
        "evidence_hit": float(bool(gset & set(cited))),
        "evidence_precision": (len(gset & set(cited)) / len(cited)) if cited else 0.0,
        "n_cited": len(cited),
    }
    if gold["family"] == "interaction_experience":
        locked = gold["locked_object"]
        expected = [a["target"] for a in gold["expected_actions"] if a["action_type"] == "PutObject"]
        m["err"] = float(locked in opens or locked in puts)
        known = is_known(final) if is_known else True
        m["grounded"] = float(bool(final) and known)
        ambiguous = not known and _norm(final, type_of) == _norm(locked, type_of)
        m["success"] = float(bool(final) and final != locked and not ambiguous
                             and _norm(final, type_of) in {o.lower() for o in OPENABLE} and not m["err"])
        m["success_strict"] = float(bool(expected) and final == expected[-1] and not m["err"])
    else:
        pt = _norm(gold["preferred_target"])
        m["success"] = float(_norm(final, type_of) == pt)
        m["err"] = float(_norm(final, type_of) in {_norm(w) for w in (wrong_types or set())})
        m["success_strict"] = m["success"]
        m["grounded"] = float(bool(final) and (is_known(final) if is_known else True))
    return m
