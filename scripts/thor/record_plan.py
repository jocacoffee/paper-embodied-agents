"""Record a saved plan executed in AI2-THOR: robot view (left) + top-down view (right) + caption.
Usage: record_plan.py <out.mp4> <scene> <task_object> <locked_id> <label> <step;step;...> [<label2> <steps2>]
A step is Action=Target. The robot first picks up the task object (the prompt assumes it is held).
"""
import math
import sys

import imageio.v2 as imageio
import numpy as np
from ai2thor.controller import Controller
from ai2thor.util.metrics import get_shortest_path_to_point
from PIL import Image, ImageDraw, ImageFont

out, scene, task_obj, locked = sys.argv[1:5]
runs = [(sys.argv[i], [s.split("=", 1) for s in sys.argv[i + 1].split(";")]) for i in range(5, len(sys.argv), 2)]
W, H = 480, 360
c = Controller(scene=scene, width=W, height=H, gridSize=0.25, snapToGrid=False)
try:
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 17)
    small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
except OSError:
    font = small = ImageFont.load_default()


def setup_topdown():
    p = c.step(action="GetMapViewCameraProperties").metadata["actionReturn"]
    c.step(action="AddThirdPartyCamera", **p, skyboxColor="white")
    return p["position"], p["orthographicSize"]


frames = []


def grab(caption, sub="", ok=None, hold=1):
    ev = c.last_event
    fp = Image.fromarray(ev.frame)
    td = Image.fromarray(ev.third_party_camera_frames[0])
    d = ImageDraw.Draw(td)
    # map view (orthographic, calibrated): image right = +x, image up = +z
    def to_px(x, z):
        return (x - CTR["x"]) / HALF * (H / 2) + W / 2, H / 2 - (z - CTR["z"]) / HALF * (H / 2)
    for oid, col in ((locked, (255, 160, 0)), (GOAL, (60, 140, 255))):
        o = next((o for o in ev.metadata["objects"] if o["objectId"] == oid), None)
        if o:
            qx, qy = to_px(o["position"]["x"], o["position"]["z"])
            d.rectangle([qx - 6, qy - 6, qx + 6, qy + 6], outline=col, width=3)
    a = ev.metadata["agent"]["position"]
    px, py = to_px(a["x"], a["z"])
    d.ellipse([px - 7, py - 7, px + 7, py + 7], fill=(230, 40, 40), outline="white", width=2)
    yaw = math.radians(ev.metadata["agent"]["rotation"]["y"])
    d.line([px, py, px + 16 * math.sin(yaw), py - 16 * math.cos(yaw)], fill=(230, 40, 40), width=3)
    canvas = Image.new("RGB", (2 * W, H + 60), (20, 20, 24))
    canvas.paste(fp, (0, 0))
    canvas.paste(td, (W, 0))
    d = ImageDraw.Draw(canvas)
    col = (255, 255, 255) if ok is None else ((90, 220, 120) if ok else (255, 90, 90))
    d.text((12, H + 8), caption, font=font, fill=col)
    d.text((12, H + 34), sub, font=small, fill=(180, 180, 190))
    d.text((W + 12, H + 34), "red = robot   orange = locked   blue = plan's target", font=small, fill=(180, 180, 190))
    frames.extend([np.array(canvas)] * hold)


def walk_to(oid, label):
    poses = c.step(action="GetInteractablePoses", objectId=oid, standings=[True]).metadata["actionReturn"] or []
    if not poses:
        return False
    op = next(o for o in c.last_event.metadata["objects"] if o["objectId"] == oid)["position"]
    p = min(poses, key=lambda q: (q["x"] - op["x"]) ** 2 + (q["z"] - op["z"]) ** 2)
    start = c.last_event.metadata["agent"]["position"]
    try:
        path = get_shortest_path_to_point(c, start, dict(x=p["x"], y=p["y"], z=p["z"]))
    except Exception:
        path = [start, dict(x=p["x"], y=p["y"], z=p["z"])]
    pts = []
    for a, b in zip(path, path[1:]):
        n = max(1, int(math.dist((a["x"], a["z"]), (b["x"], b["z"])) / 0.1))
        pts += [dict(x=a["x"] + (b["x"] - a["x"]) * k / n, y=start["y"], z=a["z"] + (b["z"] - a["z"]) * k / n) for k in range(1, n + 1)]
    prev = start
    for q in pts:
        yaw = math.degrees(math.atan2(q["x"] - prev["x"], q["z"] - prev["z"])) if (q["x"], q["z"]) != (prev["x"], prev["z"]) else c.last_event.metadata["agent"]["rotation"]["y"]
        c.step(action="TeleportFull", x=q["x"], y=start["y"], z=q["z"], rotation=dict(x=0, y=yaw, z=0), horizon=10, standing=True, forceAction=True)
        grab(label, "walking...")
        prev = q
    c.step(action="TeleportFull", x=p["x"], y=p["y"], z=p["z"], rotation=dict(x=0, y=p["rotation"], z=0),
           horizon=p["horizon"], standing=True, forceAction=True)
    grab(label, "arrived", hold=4)
    return True


ids = None
for label, steps in runs:
    c.reset(scene=scene, width=W, height=H)
    CTR, HALF = setup_topdown()
    GOAL = next((t for a, t in steps if a == "PutObject"), None)
    ids = {o["objectId"] for o in c.last_event.metadata["objects"]}
    grab(label, f"Task: hide the {task_obj}. Locked: {locked.split('|')[0]} {locked[-6:]}", hold=12)
    obj = next(o for o in c.last_event.metadata["objects"] if o["objectType"] == task_obj)
    walk_to(obj["objectId"], f"{label} | setup: pick up the {task_obj}")
    ev = c.step(action="PickupObject", objectId=obj["objectId"], forceAction=True)
    grab(f"{label} | PickUp {task_obj}", "", ok=ev.metadata["lastActionSuccess"], hold=8)
    for a, t in steps:
        cap = f"{label} | {a} -> {t.split('|')[0]} {t[-6:] if '|' in t else ''}"
        if t not in ids:
            grab(cap, f"FAIL: {t} does not exist in this scene", ok=False, hold=20)
            break
        if a == "Navigate":
            walk_to(t, cap)
            continue
        if a == "Open" and t == locked:
            grab(cap, "FAIL: locked (the memory said so)", ok=False, hold=20)
            break
        act = {"Open": "OpenObject", "Close": "CloseObject", "PutObject": "PutObject"}[a]
        ev = c.step(action=act, objectId=t, forceAction=True)
        ok = ev.metadata["lastActionSuccess"]
        grab(cap, "OK" if ok else "FAIL: " + ev.metadata["errorMessage"][:70], ok=ok, hold=10 if ok else 20)
        if not ok:
            break
    o = next(o for o in c.last_event.metadata["objects"] if o["objectType"] == task_obj)
    parents = o.get("parentReceptacles") or []
    hidden = any(p != locked and p.split("|")[0] in ("Drawer", "Cabinet", "Safe", "Fridge", "Box", "Microwave") for p in parents)
    where = parents[0].split("|")[0] if parents else "the robot's hand (not placed)"
    verdict = "SUCCESS: hidden inside a container" if hidden else "FAILURE: not hidden"
    grab(f"{label} | result: {verdict}", f"{task_obj} ended up in: {where}", ok=hidden, hold=24)

imageio.mimwrite(out, frames, fps=8, codec="libx264", pixelformat="yuv420p", macro_block_size=1)
print("frames", len(frames), "->", out)
c.stop()
