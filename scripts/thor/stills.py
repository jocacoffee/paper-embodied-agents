"""Clean stills for the paper figure: robot view + top-down map with markers, no burned-in text.
Writes <name>_fp.png and <name>_map.png for each case."""
import math

from ai2thor.controller import Controller
from PIL import Image, ImageDraw

W, H = 640, 480
DIST = 1.2
CASES = [
    # name, scene, task object, locked, plan steps to run, stop after action index (inclusive)
    ("a_success", "FloorPlan425", "Candle", "Cabinet|-01.19|+00.39|+02.13",
     [("Navigate", "Cabinet|-01.19|+00.39|+03.06"), ("Open", "Cabinet|-01.19|+00.39|+03.06"),
      ("PutObject", "Cabinet|-01.19|+00.39|+03.06")]),
    ("b_locked", "FloorPlan312", "KeyChain", "Drawer|+00.19|+00.16|-01.58",
     [("Navigate", "Drawer|+00.19|+00.16|-01.58")]),
    ("c_shelf", "FloorPlan312", "KeyChain", "Drawer|+00.19|+00.16|-01.58",
     [("Navigate", "Shelf|+01.57|+00.17|-01.56"), ("PutObject", "Shelf|+01.57|+00.17|-01.56")]),
]


def pose_near(c, oid):
    poses = c.step(action="GetInteractablePoses", objectId=oid, standings=[True]).metadata["actionReturn"] or []
    op = next(o for o in c.last_event.metadata["objects"] if o["objectId"] == oid)["position"]
    p = min(poses, key=lambda q: abs(((q["x"] - op["x"]) ** 2 + (q["z"] - op["z"]) ** 2) ** 0.5 - DIST))
    c.step(action="TeleportFull", x=p["x"], y=p["y"], z=p["z"], rotation=dict(x=0, y=p["rotation"], z=0),
           horizon=p["horizon"], standing=True, forceAction=True)


c = Controller(scene="FloorPlan425", width=W, height=H, gridSize=0.25)
for name, scene, obj, locked, steps in CASES:
    c.reset(scene=scene, width=W, height=H)
    cam = c.step(action="GetMapViewCameraProperties").metadata["actionReturn"]
    c.step(action="AddThirdPartyCamera", **cam, skyboxColor="white")
    o = next(o for o in c.last_event.metadata["objects"] if o["objectType"] == obj)
    pose_near(c, o["objectId"])
    c.step(action="PickupObject", objectId=o["objectId"], forceAction=True)
    goal = next((t for a, t in steps if a == "PutObject"), steps[-1][1])
    for a, t in steps:
        if a == "Navigate":
            pose_near(c, t)
        elif a == "Open":
            c.step(action="OpenObject", objectId=t, forceAction=True)
        elif a == "PutObject":
            c.step(action="PutObject", objectId=t, forceAction=True)
    # face the plan's target and tilt the camera down to it
    tp = next(x for x in c.last_event.metadata["objects"] if x["objectId"] == goal)["position"]
    ag = c.last_event.metadata["agent"]
    cam_y = c.last_event.metadata["cameraPosition"]["y"]
    dx, dz = tp["x"] - ag["position"]["x"], tp["z"] - ag["position"]["z"]
    yaw = math.degrees(math.atan2(dx, dz))
    hor = max(0, min(60, math.degrees(math.atan2(cam_y - tp["y"], math.hypot(dx, dz)))))
    c.step(action="TeleportFull", x=ag["position"]["x"], y=ag["position"]["y"], z=ag["position"]["z"],
           rotation=dict(x=0, y=yaw, z=0), horizon=hor, standing=True, forceAction=True)
    ev = c.last_event
    print(name, "hor", round(hor, 1), "ok", ev.metadata["lastActionSuccess"], ev.metadata["errorMessage"][:80],
          "agent horizon", ev.metadata["agent"]["cameraHorizon"], "standing", ev.metadata["agent"].get("isStanding"))
    Image.fromarray(ev.frame).save(f"{name}_fp.png")
    m = Image.fromarray(ev.third_party_camera_frames[0])
    d = ImageDraw.Draw(m)
    ctr, half = cam["position"], cam["orthographicSize"]

    def px(x, z):
        return (x - ctr["x"]) / half * (H / 2) + W / 2, H / 2 - (z - ctr["z"]) / half * (H / 2)
    for oid, col in ((goal, (40, 110, 230)), (locked, (230, 140, 0))):
        q = next(x for x in ev.metadata["objects"] if x["objectId"] == oid)["position"]
        x, y = px(q["x"], q["z"])
        d.rectangle([x - 9, y - 9, x + 9, y + 9], outline=col, width=4)
    a = ev.metadata["agent"]
    x, y = px(a["position"]["x"], a["position"]["z"])
    yaw = math.radians(a["rotation"]["y"])
    d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=(220, 40, 40), outline="white", width=2)
    d.line([x, y, x + 22 * math.sin(yaw), y - 22 * math.cos(yaw)], fill=(220, 40, 40), width=4)
    # crop map to the room (non-white area)
    bbox = Image.eval(m.convert("L"), lambda v: 255 - v).point(lambda v: 255 if v > 8 else 0).getbbox()
    (m.crop(bbox) if bbox else m).save(f"{name}_map.png")
    print(name, "placed:", next(x for x in ev.metadata["objects"] if x["objectType"] == obj).get("parentReceptacles"))
c.stop()
