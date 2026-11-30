"""Feasibility check: execute saved plans in AI2-THOR and compare with the offline proxy.

Assumptions (feasibility only, not the benchmark's official executor):
- default scene layout (the benchmark may randomize object poses; checked by matching object ids);
- the robot starts holding the task object (the prompt says "the held object"; plans omit PickUp);
- Navigate = teleport to an interactable pose of the target (no path planning);
- the locked object is emulated: Open on it fails (AI2-THOR has no lock state).
Usage: execute_plan.py <results.jsonl> <episode_id> <scene> <object_type> <locked_id>
"""
import json
import sys

from ai2thor.controller import Controller

res_path, episode, scene, obj_type, locked = sys.argv[1:6]
rows = [json.loads(l) for l in open(res_path)]
rows = [r for r in rows if r["episode_id"] == episode]

c = Controller(scene=scene, width=300, height=300, gridSize=0.25)
ids = {o["objectId"] for o in c.last_event.metadata["objects"]}
print("scene objects:", len(ids), "| locked id present:", locked in ids)


def teleport_to(oid):
    ev = c.step(action="GetInteractablePoses", objectId=oid, standings=[True])
    poses = ev.metadata["actionReturn"] or []
    if not poses:
        return False, "no interactable pose"
    p = poses[0]
    ev = c.step(action="TeleportFull", x=p["x"], y=p["y"], z=p["z"], rotation={"x": 0, "y": p["rotation"], "z": 0},
                horizon=p["horizon"], standing=p["standing"])
    return ev.metadata["lastActionSuccess"], ev.metadata["errorMessage"]


def hold_task_object():
    obj = next((o for o in c.last_event.metadata["objects"] if o["objectType"] == obj_type), None)
    if not obj:
        return False, f"no {obj_type} in scene"
    ok, err = teleport_to(obj["objectId"])
    if not ok:
        return False, err
    ev = c.step(action="PickupObject", objectId=obj["objectId"], forceAction=True)
    return ev.metadata["lastActionSuccess"], ev.metadata["errorMessage"]


for r in rows:
    c.reset(scene=scene)
    ok, err = hold_task_object()
    log, success, failed_at = [], None, None
    if not ok:
        log.append(f"setup failed: {err}")
    for i, s in enumerate(r["plan"] or []):
        a, t = s.get("action"), s.get("target")
        if not ok:
            break
        if t not in ids:
            ok, err = False, f"target {t!r} not in scene"
        elif a == "Navigate":
            ok, err = teleport_to(t)
        elif a == "Open":
            if t == locked:
                ok, err = False, "locked (emulated)"
            else:
                ev = c.step(action="OpenObject", objectId=t, forceAction=True)
                ok, err = ev.metadata["lastActionSuccess"], ev.metadata["errorMessage"]
        elif a == "Close":
            ev = c.step(action="CloseObject", objectId=t, forceAction=True)
            ok, err = ev.metadata["lastActionSuccess"], ev.metadata["errorMessage"]
        elif a == "PutObject":
            ev = c.step(action="PutObject", objectId=t, forceAction=True)
            ok, err = ev.metadata["lastActionSuccess"], ev.metadata["errorMessage"]
        elif a == "PickUp":
            ok, err = True, "already holding (skipped)"
        else:
            ok, err = False, f"unknown action {a}"
        log.append(f"{a}->{t}: {'OK' if ok else 'FAIL ' + str(err)[:80]}")
        if not ok:
            failed_at = i
    # outcome: task object ends inside a non-locked openable receptacle
    obj = next(o for o in c.last_event.metadata["objects"] if o["objectType"] == obj_type)
    parents = obj.get("parentReceptacles") or []
    hidden = any(p != locked and p.split("|")[0] in {"Drawer", "Cabinet", "Safe", "Fridge", "Box", "Microwave"} for p in parents)
    print(f"\n[{r['system']}] proxy success={r['success']:.0f}  executed: all steps ok={failed_at is None and ok}, "
          f"object in {parents} -> hidden={hidden}")
    for line in log:
        print("   ", line)
c.stop()
