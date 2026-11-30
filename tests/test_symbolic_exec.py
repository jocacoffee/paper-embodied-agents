"""Symbolic executor: precondition checks on toy scenes (no data needed)."""
from hem.evaluation.symbolic_exec import Scene, execute

LOCKED = "Drawer|+00.44|+00.32|+02.19"
OTHER = "Drawer|+00.44|+00.32|+03.31"
SCENE = Scene({LOCKED: "Drawer", OTHER: "Drawer", "Shelf|1": "Shelf", "Sink|5|1|0___0": "SinkBasin",
               "SoapBottle|+00.60|+00.81|+03.41": "SoapBottle"})


def step(a, t):
    return {"action": a, "target": t}


def l2(plan, strict=False):
    return execute(plan, SCENE, "SoapBottle", "interaction_experience", locked=LOCKED, strict=strict)


def test_l2_other_drawer_succeeds():
    r = l2([step("Navigate", OTHER), step("Open", OTHER), step("PutObject", OTHER), step("Close", OTHER)])
    assert r.success and r.placed_in == OTHER


def test_l2_locked_drawer_fails_at_open():
    r = l2([step("Navigate", LOCKED), step("Open", LOCKED), step("PutObject", LOCKED)])
    assert not r.success and r.reason == "locked" and r.failed_step == 1


def test_put_into_closed_container_fails():
    r = l2([step("Navigate", OTHER), step("PutObject", OTHER)])
    assert not r.success and r.reason == "receptacle closed"


def test_close_before_put_fails():
    r = l2([step("Open", OTHER), step("Close", OTHER), step("PutObject", OTHER)])
    assert not r.success and r.reason == "receptacle closed"


def test_room_navigation_is_noop_unless_strict():
    plan = [step("Navigate", "Bathroom"), step("Open", OTHER), step("PutObject", OTHER)]
    assert l2(plan).success
    r = l2(plan, strict=True)
    assert not r.success and r.failed_step == 0


def test_target_not_in_scene_fails():
    r = l2([step("Navigate", "Safe"), step("Open", "Safe"), step("PutObject", "Safe")])
    assert not r.success and r.reason == "type not in scene"


def test_ambiguous_type_including_locked_fails():
    r = l2([step("Open", "Drawer"), step("PutObject", "Drawer")])
    assert not r.success and "ambiguous" in r.reason


def test_unique_bare_type_and_alias_resolve():
    r = execute([step("PutObject", "Shelf_1")], SCENE, "Fork", "experience_generalization", preferred="Shelf")
    assert r.success and r.placed_in == "Shelf|1"


def test_l2_surface_is_not_hidden():
    r = l2([step("Navigate", "Shelf|1"), step("PutObject", "Shelf|1")])
    assert not r.success and r.reason == "placed outside an openable container"


def test_l3_type_match_and_mismatch():
    ok = execute([step("PutObject", "Sink|5|1|0___0")], SCENE, "DishSponge", "experience_generalization",
                 preferred="SinkBasin")
    bad = execute([step("PutObject", "Shelf|1")], SCENE, "DishSponge", "experience_generalization",
                  preferred="SinkBasin")
    assert ok.success and not bad.success and bad.reason == "wrong receptacle type"


def test_strict_requires_navigation():
    plan = [step("Open", OTHER), step("PutObject", OTHER)]
    assert l2(plan).success
    r = l2(plan, strict=True)
    assert not r.success and r.reason == "not at target (no Navigate)"
    assert l2([step("Navigate", "Drawer|+00.44|+00.32|+03.31"), *plan], strict=True).success


def test_pickup_of_task_object_and_empty_plan():
    r = l2([step("PickUp", "SoapBottle"), step("Open", OTHER), step("PutObject", OTHER)])
    assert r.success
    assert execute([], SCENE, "SoapBottle", "interaction_experience", locked=LOCKED).reason == "empty plan"
