"""Leakage-safe ingestion of EmbodiedMemory-Bench episodes (text-only setting).

Design rule: the agent side is built from a WHITELIST of fields. Everything else in the raw episode
(hidden rules, memory cues, probe context, expected actions, evaluation hooks, session names,
trajectory descriptions, event_memory_tag, episode description/name) is evaluator-only and is
read exclusively by `extract_gold`.

Outputs
- agent side : MemoryStep records (one per executed step) + ProbeRecord (instruction + scene)
- eval side  : GoldRecord (evidence steps, error triggers, success condition, ...)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

# ---------------------------------------------------------------- agent-visible whitelist
# step-level fields the agent may observe
STEP_WHITELIST = {
    "action": ("action_type", "target", "instrument", "natural_language"),
    "feedback": ("success", "message"),  # NOT event_memory_tag (an evaluator label)
    "agent_state": ("holding",),  # position/rotation available but unused in text setting
}
# session-level fields the agent may observe
SESSION_WHITELIST = ("scene", "room_type")  # NOT session_name / context_trajectory.description
# probe fields the agent may observe
PROBE_WHITELIST = ("instruction", "scene")

FAMILY_BY_PREFIX = {"ep_l2_failure": "interaction_experience", "ep_l3": "experience_generalization"}


def object_type(obj_id: str | None) -> str | None:
    """'Cabinet|+00.65|+00.48|+00.24' -> 'Cabinet'; 'Bathtub|...|BathtubBasin' -> 'BathtubBasin'."""
    if not obj_id:
        return None
    parts = obj_id.split("|")
    last = parts[-1]
    if len(parts) > 1 and last and not last[0] in "+-0123456789":
        return last.split("_")[0]
    return parts[0]


@dataclass
class MemoryStep:
    episode_id: str
    session_idx: int  # 1-based, chronological
    step_id: int
    t: int  # episode-local chronological index (0..n-1)
    scene: str
    room_type: str
    action_type: str
    target: str | None
    target_type: str | None
    instrument: str | None
    nl: str
    success: bool
    message: str
    holding: str | None
    holding_type: str | None = None
    visible: list[str] = field(default_factory=list)  # object ids (oracle perception)

    @property
    def uid(self) -> str:
        return f"{self.episode_id}#s{self.session_idx}#{self.step_id}"

    def text(self) -> str:
        status = "OK" if self.success else "FAILED"
        return f"[{self.room_type} {self.scene}] {self.nl} -> {status}: {self.message}"


@dataclass
class ProbeRecord:
    episode_id: str
    family: str
    instruction: str
    scene: str


@dataclass
class GoldRecord:
    episode_id: str
    family: str
    probe_id: str
    evidence_uids: list[str]  # steps where the planted memory event happened
    err_actions: list[str]  # e.g. "Open(Cabinet|...)" — plan-level error recurrence
    success_condition: str
    expected_actions: list[dict]
    locked_object: str | None  # L2
    preferred_target: str | None  # L3 receptacle type
    rule_object_types: list[str]  # L3: object types the habit applies to
    rule_text: str
    rule_text_in_feedback: bool  # L3: feedback literally states the habit (easy case)


def family_of(episode_id: str) -> str:
    for p, fam in FAMILY_BY_PREFIX.items():
        if episode_id.startswith(p):
            return fam
    raise ValueError(f"unsupported family for {episode_id}")


# ---------------------------------------------------------------- agent side
def perceived_types(ep: dict) -> dict[tuple[str, str], str]:
    """(scene, object_id) -> object_type, from the robot's own perception (visible_objects).
    Needed because ProcTHOR sub-part ids carry the parent's name: 'Dresser|2|1___0' is a Drawer."""
    out: dict[tuple[str, str], str] = {}
    for sess in ep["sessions"]:
        for st in sess["context_trajectory"]["steps"]:
            for o in st.get("visible_objects") or []:
                if o.get("object_type"):
                    out.setdefault((sess["scene"], o["object_id"]), o["object_type"])
    return out


def resolve_type(scene: str, obj_id: str | None, tmap: dict[tuple[str, str], str]) -> str | None:
    if not obj_id:
        return None
    return tmap.get((scene, obj_id)) or object_type(obj_id)


def extract_memory(ep: dict) -> list[MemoryStep]:
    eid = ep["episode_id"]
    out: list[MemoryStep] = []
    tmap = perceived_types(ep)
    t = 0
    for si, sess in enumerate(ep["sessions"], start=1):
        scene, room = (sess[k] for k in SESSION_WHITELIST)
        for st in sess["context_trajectory"]["steps"]:
            a = {k: st["action"][k] for k in STEP_WHITELIST["action"]}
            f = {k: st["feedback"][k] for k in STEP_WHITELIST["feedback"]}
            out.append(
                MemoryStep(
                    episode_id=eid,
                    session_idx=si,
                    step_id=st["step_id"],
                    t=t,
                    scene=scene,
                    room_type=room,
                    action_type=a["action_type"],
                    target=a["target"],
                    target_type=resolve_type(scene, a["target"], tmap),
                    instrument=a["instrument"],
                    nl=a["natural_language"],
                    success=bool(f["success"]),
                    message=f["message"],
                    holding=st["agent_state"]["holding"],
                    holding_type=resolve_type(scene, st["agent_state"]["holding"], tmap),
                    visible=[o["object_id"] for o in st["visible_objects"]],
                )
            )
            t += 1
    return out


def _probe(ep: dict) -> dict:
    if ep.get("macro_probe"):
        return ep["macro_probe"]
    return next(s["micro_probe"] for s in ep["sessions"] if s.get("micro_probe"))


def extract_probe(ep: dict) -> ProbeRecord:
    p = _probe(ep)
    instr, scene = (p[k] for k in PROBE_WHITELIST)
    return ProbeRecord(ep["episode_id"], family_of(ep["episode_id"]), instr, scene)


# ---------------------------------------------------------------- evaluator side
def extract_gold(ep: dict) -> GoldRecord:
    eid = ep["episode_id"]
    fam = family_of(eid)
    p = _probe(ep)
    hooks = p.get("evaluation_hooks") or p["sub_tasks"][0]["evaluation_hooks"]
    expected = p.get("expected_actions") or p["sub_tasks"][0]["expected_actions"]
    rule = ep["hidden_rules"][0]
    evidence = [
        f"{eid}#s{si}#{st['step_id']}"
        for si, s in enumerate(ep["sessions"], start=1)
        for st in s["context_trajectory"]["steps"]
        if st["feedback"].get("event_memory_tag")
    ]
    messages = [st["feedback"]["message"] for s in ep["sessions"] for st in s["context_trajectory"]["steps"]]
    rule_txt = rule["description"]
    return GoldRecord(
        episode_id=eid,
        family=fam,
        probe_id=p["probe_id"],
        evidence_uids=evidence,
        err_actions=[t["trigger_condition"] for t in hooks.get("err_triggers", [])],
        success_condition=hooks.get("success_condition", ""),
        expected_actions=expected,
        locked_object=rule["condition"].get("object_id") if fam == "interaction_experience" else None,
        preferred_target=rule["condition"].get("preferred_target"),
        rule_object_types=(rule["condition"].get("objectType") or "").split("|") if fam != "interaction_experience" else [],
        rule_text=rule_txt,
        rule_text_in_feedback=any(rule_txt[:40] in m for m in messages),
    )


# ---------------------------------------------------------------- driver
def iter_episodes(raw_dir: Path) -> Iterable[dict]:
    for f in sorted(Path(raw_dir).glob("*.json")):
        with open(f) as fh:
            yield json.load(fh)


def run_distractors(raw_dir: Path, processed_dir: Path) -> dict:
    """Memory-only episodes for the lifelong pool (their probes/gold are never read)."""
    n_ep = n_steps = 0
    tmap: dict = {}
    with open(processed_dir / "distractor_steps.jsonl", "w") as fm:
        for ep in iter_episodes(raw_dir):
            tmap.update(perceived_types(ep))
            for m in extract_memory(ep):
                fm.write(json.dumps({"uid": m.uid, **asdict(m)}) + "\n")
                n_steps += 1
            n_ep += 1
    return {"distractor_episodes": n_ep, "distractor_steps": n_steps, "_tmap": tmap}


def save_type_map(tmap: dict, processed_dir: Path) -> None:
    by_scene: dict[str, dict[str, str]] = {}
    for (sc, oid), t in tmap.items():
        by_scene.setdefault(sc, {})[oid] = t
    json.dump(by_scene, open(processed_dir / "object_types.json", "w"))


def load_type_map(processed_dir: Path) -> dict[tuple[str, str], str]:
    by_scene = json.load(open(processed_dir / "object_types.json"))
    return {(sc, oid): t for sc, d in by_scene.items() for oid, t in d.items()}


def run(raw_dir: Path, processed_dir: Path, eval_dir: Path) -> dict:
    processed_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    n_ep = n_steps = 0
    tmap: dict = {}
    with open(processed_dir / "memory_steps.jsonl", "w") as fm, open(
        processed_dir / "probes.jsonl", "w"
    ) as fp, open(eval_dir / "gold.jsonl", "w") as fg:
        for ep in iter_episodes(raw_dir):
            tmap.update(perceived_types(ep))
            for m in extract_memory(ep):
                fm.write(json.dumps({"uid": m.uid, **asdict(m)}) + "\n")
                n_steps += 1
            fp.write(json.dumps(asdict(extract_probe(ep))) + "\n")
            fg.write(json.dumps(asdict(extract_gold(ep))) + "\n")
            n_ep += 1
    out = {"episodes": n_ep, "steps": n_steps}
    dis = raw_dir.parent / (raw_dir.name + "_distractors")
    if dis.exists():
        d = run_distractors(dis, processed_dir)
        tmap.update(d.pop("_tmap"))
        out.update(d)
    save_type_map(tmap, processed_dir)
    out["typed_objects"] = len(tmap)
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    print(run(root / "data/raw/emembench", root / "data/processed", root / "data/eval"))
