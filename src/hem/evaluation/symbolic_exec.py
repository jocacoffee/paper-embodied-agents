"""Symbolic (precondition-checking) execution of a saved plan — post hoc, added 2026-11-30.

Not the benchmark's official executor (unreleased). Physical execution in AI2-THOR was tried first and
rejected: the benchmark's own expected placements can be physically impossible there (a SoapBottle does
not fit the drawer of its gold plan in FloorPlan409), so the benchmark's semantics are symbolic.

World model per probe scene: every object the benchmark records in that scene (object_types.json), with
its perceived type. The robot starts holding the task object (the prompt speaks of "the held object").
Open-loop: execution stops at the first failed step.

Action preconditions
  Navigate t   t resolves to a scene object (an id, or a type with exactly one instance); a room name
               (Bathroom, ...) is a no-op, and a failure only in strict mode
  PickUp t     t is the task object (by id or type), or a scene object; the robot then holds it
  Open t       t is in the scene, openable, and not the locked object (L2)
  Close t      t is in the scene and openable
  PutObject t  t is in the scene, the robot holds the task object, and t is open if openable
  strict mode: Open/Close/PutObject also require the last Navigate to have reached t (or its parent:
  Dresser|4|1 reaches the drawer Dresser|4|1___2)
Outcome
  L2 success: the task object ends in an openable receptacle that is not the locked object
  L3 success: the task object ends in a receptacle of the preferred type
"""
from __future__ import annotations

from dataclasses import dataclass, field

from hem.generation.planner import OPENABLE
from hem.ingestion.ingest import object_type

OPENABLE_L = {t.lower() for t in OPENABLE}
ROOMS = {"bathroom", "bedroom", "kitchen", "livingroom"}


def _norm(t: str | None) -> str:
    return (t or "").replace(" ", "").lower()


@dataclass
class ExecResult:
    success: bool
    failed_step: int | None = None
    reason: str = ""
    placed_in: str | None = None
    log: list[str] = field(default_factory=list)


class Scene:
    def __init__(self, objects: dict[str, str]):
        """objects: object id -> perceived type (one probe scene)."""
        self.types = {o: t for o, t in objects.items()}
        self.by_type: dict[str, list[str]] = {}
        for o, t in objects.items():
            self.by_type.setdefault(_norm(t), []).append(o)

    def type_of(self, oid: str) -> str:
        return _norm(self.types.get(oid) or object_type(oid))

    def resolve(self, target: str | None, avoid: str | None = None) -> tuple[str | None, str]:
        """Plan target -> scene object id, or (None, reason)."""
        t = str(target or "").strip().strip("<>")
        if not t:
            return None, "empty target"
        if t in self.types:
            return t, ""
        if "|" in t:
            return None, "id not in scene"
        cands = self.by_type.get(_norm(t.rsplit("_", 1)[0] if t.rsplit("_", 1)[-1].isdigit() else t), [])
        if len(cands) == 1:
            return cands[0], ""
        if not cands:
            return None, "type not in scene"
        if avoid and avoid in cands:
            return None, "ambiguous type that includes the locked object"
        return cands[0], ""


def _reaches(nav: str | None, t: str) -> bool:
    return nav is not None and (nav == t or t.startswith(nav + "___") or nav.startswith(t + "___")
                                or t.split("___")[0] == nav.split("___")[0])


def execute(plan, scene: Scene, task_object: str, family: str, locked: str | None = None,
            preferred: str | None = None, strict: bool = False) -> ExecResult:
    steps = [s for s in (plan or []) if isinstance(s, dict)]
    res = ExecResult(success=False)
    if not steps:
        res.reason = "empty plan"
        return res
    holding: str | None = task_object
    opened: set[str] = set()
    nav: str | None = None
    placed: str | None = None
    for i, s in enumerate(steps):
        a = str(s.get("action", "")).strip()
        al = a.lower()
        tgt = s.get("target")
        if al == "pickup":
            tl = _norm(str(tgt or ""))
            if tl in (_norm(task_object), "") or tl.startswith(_norm(task_object) + "|"):
                holding = task_object
                placed = None
                res.log.append(f"{a} {tgt}: ok")
                continue
        if al == "navigate" and _norm(str(tgt or "")) in ROOMS:
            if strict:
                res.failed_step, res.reason = i, "navigate to a room, not an object"
                res.log.append(f"{a} {tgt}: FAIL {res.reason}")
                break
            res.log.append(f"{a} {tgt}: ok (room, no-op)")
            continue
        oid, why = scene.resolve(tgt, avoid=locked)
        fail = None
        if oid is None:
            fail = why
        elif al == "navigate":
            nav = oid
        elif al == "pickup":
            holding = oid
        elif al in ("open", "close", "putobject"):
            if strict and not _reaches(nav, oid):
                fail = "not at target (no Navigate)"
            elif al == "open":
                if scene.type_of(oid) not in OPENABLE_L:
                    fail = "not openable"
                elif locked and oid == locked:
                    fail = "locked"
                else:
                    opened.add(oid)
            elif al == "close":
                if scene.type_of(oid) not in OPENABLE_L:
                    fail = "not openable"
                else:
                    opened.discard(oid)
            else:  # putobject
                if holding != task_object:
                    fail = "not holding the task object"
                elif scene.type_of(oid) in OPENABLE_L and oid not in opened:
                    fail = "receptacle closed"
                else:
                    placed, holding = oid, None
        else:
            fail = f"unknown action {a!r}"
        res.log.append(f"{a} {tgt}: " + ("ok" if fail is None else "FAIL " + fail))
        if fail:
            res.failed_step, res.reason = i, fail
            break
    res.placed_in = placed
    if placed is None:
        res.reason = res.reason or "object never placed"
        return res
    pt = scene.type_of(placed)
    if family == "interaction_experience":
        res.success = pt in OPENABLE_L and placed != locked
        if not res.success and not res.reason:
            res.reason = "placed outside an openable container"
    else:
        res.success = pt == _norm(preferred)
        if not res.success and not res.reason:
            res.reason = "wrong receptacle type"
    return res
