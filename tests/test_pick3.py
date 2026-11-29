"""pick3: run3's picker inside the taught pick-and-place runner."""
from types import SimpleNamespace

from src.paving import pick3, stack
from src.paving.robot import Pose

STORE = {"row_pick": dict(x=-785.0, y=-141.0, z=-121.0, q=[0.5, 0.5, 0.5, 0.5], conf=[-2, 0, -2, 0])}


def poses(*xy):
    return [dict(centre_xy_mm=[x, y], top_z_mm=-166.0, yaw_from_base_y_deg=1.0, size_mm=[196.0, 96.0], outline_iou=0.95)
            for x, y in xy]


def test_walks_to_the_next_closest_stone_when_the_closest_fails(monkeypatch):
    monkeypatch.setattr(pick3, "stone_poses", lambda det, close: poses((-860, -143), (-1064, -152)))

    def qualify(close, pose, s):
        x = pose["centre_xy_mm"][0]
        return SimpleNamespace(ok=x < -1000, reason="" if x < -1000 else "something higher stands right next to it",
                               x=x, y=pose["centre_xy_mm"][1], yaw=1.0, layer=0)
    monkeypatch.setattr(pick3.pile_model, "qualify", qualify)
    said = []
    st = pick3.choose(None, None, stack.site(), said.append)
    assert st.x == -1064 and len(said) == 2 and "higher" in said[0]


def test_offline_pick_gives_the_pressed_tool_pose(monkeypatch):
    s = stack.site()
    st = stack.Stone(-1064.0, -152.0, 1.2, True, -166.0, 0, -166.0, 90.0, yaw=1.2, ok=True)
    monkeypatch.setattr(pick3, "choose", lambda det, close, s, out=print: st)
    pk = pick3.offline_pick(None, None, STORE, s, det=object())
    assert isinstance(pk, Pose) and abs(pk.z - s["pressed_z"]) < 1e-6


def test_nothing_passes_gives_no_pick(monkeypatch):
    monkeypatch.setattr(pick3, "choose", lambda det, close, s, out=print: None)
    assert pick3.offline_pick(None, None, STORE, stack.site(), det=object()) is None


def test_runner_places_at_the_taught_plan_slots_in_order():
    from src.paving import run
    pick = Pose(-785.0, -141.0, -121.0, (0.5, 0.5, 0.5, 0.5))
    slots = [Pose(-445.0, -749.0, -243.0, (0.5, 0.5, 0.5, 0.5)), Pose(-371.0, -654.0, -295.0, (0.5, 0.5, 0.5, 0.5))]
    plan = run.build_plan(pick, slots[0], 2, pick_dir=(0.0, 1.0), places=slots)
    assert [t["place"] for t in plan] == slots
    assert plan[0]["carry_z"] >= -243 + 150


def test_grid_picks_follow_the_brick_size_closest_first():
    from src.paving import run
    anchor = Pose(-776.0, -151.0, -114.0, (0.5, 0.5, 0.5, 0.5))
    picks = run.grid_picks(anchor, "3x2", (-1.0, 0.0), (0.0, -1.0), skip="1,0")
    labels = [lab for lab, _ in picks]
    assert labels[0] == "0,0" and "1,0" not in labels and len(labels) == 5
    p = dict(picks)
    assert (p["2,0"].x, p["2,0"].y, p["2,0"].z) == (-972.0, -151.0, -114.0)
    assert (p["0,1"].x, p["0,1"].y) == (-776.0, -349.0)


def test_camera_pick_on_a_higher_layer_raises_the_carry():
    from src.paving import run
    from src.paving.robot import fake
    pick = Pose(-785.0, -141.0, -121.0, (0.5, 0.5, 0.5, 0.5))
    place = Pose(-189.0, -621.0, -292.0, (0.5, 0.5, 0.5, 0.5))
    plan = run.build_plan(pick, place, 1, pick_dir=(0.0, 1.0))
    high = Pose(-1125.0, -328.0, -41.0, (0.5, 0.5, 0.5, 0.5))
    fake.LIMITS.update({"x": (-1500, 1050), "y": (-800, 800), "z": (-320, 950)})
    robot = run.connect(fake=True)
    log = run.run(robot, plan, held_check=run.held_auto, pick_provider=lambda r, t: high, out=lambda *a: None,
                  box={"x": (-1500, 1050), "y": (-800, 800), "z": (-320, 950)})
    assert log["result"] == "done"


def test_slide_in_lowers_beside_the_slot_then_moves_diagonally_in(tmp_path):
    import json as js
    from src.paving import run

    class Bot:
        def __init__(self):
            self.p, self.moves, self.vac = Pose(0.0, 0.0, 100.0, (1, 0, 0, 0)), [], True
        def pose(self): return self.p
        def move(self, p, speed=30, linear=True): self.moves.append((round(p.x), round(p.y), round(p.z), speed)); self.p = p
        def vacuum(self, on): self.vac = on
    b = Bot()
    run.set_down(b, 10.0, 20.0, -17.0, (1, 0, 0, 0), (0, 0, 0, 0), slide=(25.0, -25.0, 8.0))
    assert b.moves[-2][:3] == (35, -5, 8) and b.moves[-1][:3] == (10, 20, 0) and b.moves[-1][3] == 5 and b.vac is False
    rows = [dict(x=35.0, y=-5.0, z=60.0, suction_on=True), dict(x=35.0, y=-5.0, z=8.0, suction_on=True),
            dict(x=22.0, y=8.0, z=4.0, suction_on=True), dict(x=10.0, y=20.0, z=0.0, suction_on=True),
            dict(x=10.0, y=20.0, z=0.0, suction_on=False)]
    (tmp_path / "poses.jsonl").write_text("\n".join(js.dumps(r) for r in rows))
    assert run.learn_slide(tmp_path) == (25.0, -25.0, 8.0)


def test_learn_grip_turns_a_hand_correction_into_the_offset():
    from src.paving import learn_grip
    planned = Pose(-1082.0, -157.0, -119.0, (1, 0, 0, 0))
    # operator pushed the gripper 10 mm toward +x (across, the stone's long side along base y) and 4 mm along +y
    actual = Pose(-1072.0, -153.0, -119.0, (1, 0, 0, 0))
    corr = learn_grip.correction(planned, actual, 0.0)
    assert [round(v, 1) for v in corr] == [10.0, 4.0]
    out, along = learn_grip.updated(17.8, 16.1, corr, 1.0)
    # with the new offset the tool goes 10 mm further +x: tool = centre - (out, along)
    assert round(out, 1) == 7.8 and round(along, 1) == 12.1


def _sweep_scene(wrist_patch=None, wrist_seen=1.0):
    """A flat layer at z -170 seen around a stone at (-1000, -150); the camera sits toward +x of the tool, so the wrist
    side is toward -x. wrist_patch = (x0, x1, y0, y1, z) raises a patch; wrist_seen < 1 cuts the depth view off there."""
    import numpy as np
    from src.paving import stack
    s = stack.site()
    st = SimpleNamespace(x=-1000.0, y=-150.0, yaw=0.0, top_z=-170.0)
    tool = stack.tool_xy((st.x, st.y), st.yaw, s)
    xs, ys = np.meshgrid(np.arange(tool[0] - 300, tool[0] + 200, 5.0), np.arange(tool[1] - 200, tool[1] + 200, 5.0))
    B = np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, -170.0)]
    if wrist_patch:
        x0, x1, y0, y1, z = wrist_patch
        B[(B[:, 0] >= tool[0] + x0) & (B[:, 0] <= tool[0] + x1) & (B[:, 1] >= tool[1] + y0) & (B[:, 1] <= tool[1] + y1), 2] = z
    if wrist_seen < 1.0:                                     # the depth view ends partway into the wrist zone
        B = B[B[:, 0] > tool[0] - 110 - 120 * wrist_seen]
    cam_in_tool = np.eye(4)
    close = SimpleNamespace(B=B, cam_in_tool=cam_in_tool)
    return close, st, s, tool


def test_wrist_side_refuses_a_small_higher_patch_and_an_unseen_side(monkeypatch):
    """29 Nov 09:10: the wrist housing landed on a stack one layer up that filled under 20 % of the seen wrist zone,
    with the rest of the zone outside the depth view."""
    import numpy as np
    from src.paving import pick3, stack
    monkeypatch.setattr(stack, "camera_xy", lambda tool, yaw, cam: np.asarray(tool) + np.array([100.0, 0.0]))
    close, st, s, _ = _sweep_scene()
    assert pick3.sweep_blocked(close, st, s) is None                                    # flat all round: free
    close, st, s, _ = _sweep_scene(wrist_patch=(-230, -190, -40, 20, -92.0))            # 4 x 6 cm, one layer up
    assert "wrist" in pick3.sweep_blocked(close, st, s)
    close, st, s, _ = _sweep_scene(wrist_seen=0.5)                                      # half the zone not seen
    assert "seen by the camera" in pick3.sweep_blocked(close, st, s)


def test_higher_spot_finds_the_highest_layer_patch():
    import numpy as np
    from types import SimpleNamespace
    s = {"layer_top_z": -164.0, "layer_pitch": 78.0}
    xs, ys = np.meshgrid(np.arange(-1000, -700, 5.0), np.arange(-500, -200, 5.0))
    z = np.full(xs.shape, -168.0)
    high = (xs > -900) & (xs < -800) & (ys > -480) & (ys < -380)      # a stone two layers up
    z[high] = -8.0
    close = SimpleNamespace(B=np.c_[xs.ravel(), ys.ravel(), z.ravel()])
    x, y, layer = pick3.higher_spot(close, s)
    assert layer == 2 and abs(x + 850) < 20 and abs(y + 430) < 20


def test_camera_pick_takes_more_close_looks_when_the_first_has_no_stone(monkeypatch):
    """Blocked first look -> second look at the higher stones -> then the areas beside it, at most MAX_LOOKS."""
    from types import SimpleNamespace
    ref = Pose(-900.0, -120.0, -119.0, (0.5, 0.5, 0.5, 0.5))
    store = {"ref": {"x": ref.x, "y": ref.y, "z": ref.z, "q": list(ref.q), "conf": [0, 0, 0, 0]},
             "pile_view": {"joints": [0] * 6}}
    s = {"ref_pose": "ref", "layer_top_z": -164.0, "layer_pitch": 78.0}
    robot = SimpleNamespace(pose=lambda: Pose(-900.0, -120.0, 390.0, ref.q), move=lambda *a, **k: None,
                            move_joints=lambda *a, **k: None)
    det = SimpleNamespace(propose=lambda far, z: [dict(x=-980.0, y=-220.0)])
    looks = []
    monkeypatch.setattr(pick3.stack, "close_look_pose", lambda a, *r: Pose(a["x"], a["y"], 390.0, ref.q))
    monkeypatch.setattr(pick3, "higher_spot", lambda close, s: (-1160.0, -340.0, 1))
    monkeypatch.setattr(pick3, "choose", lambda det, close, s, out, skip: None)

    def grab(name):
        looks.append(name)
        return SimpleNamespace(cam_in_tool=None, B=None)
    pk, st = pick3.camera_pick(robot, store, s=s, det=det, out=lambda *a: None, grab=grab)
    assert pk is None and looks[0] == "far"
    assert looks[1:] == ["close_-980_-220", "close_-1160_-340", "close_-980_-420", "close_-980_-20"]
