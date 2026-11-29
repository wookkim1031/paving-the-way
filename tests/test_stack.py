"""src/paving/stack.py on the two real wrist-camera scans of 28 Nov (tests/data/stack) and on made-up points.

scan1: far scan, tool about 1 m above the stack. scan2: close scan, camera about 0.5 m above the stone at
(-958, 58), which lies on the reference layer with same-height neighbours on both long sides.
"""
import math
from pathlib import Path

import numpy as np
import pytest

from src.paving import stack
from src.paving.robot.base import Pose

DATA = Path(__file__).parent / "data" / "stack"
HANDEYE = DATA / "handeye.json"
REF = Pose(-785.4, -141.4, -120.8, (0.4982, 0.5010, 0.5072, 0.4935), (-2, 0, -2, 0))   # the taught pick orientation
SITE = dict(stack.SITE)


@pytest.fixture(scope="module")
def far():
    return stack.load_scan(DATA / "scan1.npz", HANDEYE)


@pytest.fixture(scope="module")
def close():
    return stack.load_scan(DATA / "scan2.npz", HANDEYE)


def cand(x=-955.0, y=59.0):
    return {"x": x, "y": y, "angle": 0.0, "long_y": True, "score": 0.0}


def test_far_scan_proposes_the_stone(far):
    cands = stack.far_candidates(far, SITE["layer_top_z"])
    assert len(cands) >= 5
    assert min(math.hypot(c["x"] + 958, c["y"] - 58) for c in cands) < 12
    assert all(c["long_y"] for c in cands[:4])                      # the stones lie with their long side along base y


def test_close_scan_measures_the_stone(close):
    st = stack.examine(close, cand(), {**SITE, "camera_room_mm": -50.0})
    assert st.ok, st.reason
    assert (st.x, st.y) == pytest.approx((-958.0, 58.0), abs=3.0)
    assert st.angle == pytest.approx(1.0, abs=0.6)
    assert st.top_z == pytest.approx(-164.0, abs=3.0) and st.layer == 0 and st.layer_z == SITE["layer_top_z"]
    assert st.checks["spread_mm"] < 8 and st.checks["cover"] >= 0.8 and st.checks["higher_next_to_it"] < 0.08


def test_stone_between_same_height_neighbours_is_refused(close):
    """The camera housing hangs over the neighbour stone: this is the grab that went wrong on 28 Nov."""
    st = stack.examine(close, cand(), SITE)
    assert not st.ok and "camera housing has no room" in st.reason
    assert abs(st.checks["camera_room_mm"]["1"]) < 15                # the surface under the camera is at the stone's own height


def test_nothing_there_is_refused(close):
    st = stack.examine(close, cand(-958.0, 300.0), SITE)             # hall floor in front of the stack
    assert not st.ok


def test_pick_pose_from_a_stone():
    st = stack.Stone(-958.0, 58.0, 1.0, True, -164.2, 0, -164.0, 70.0, yaw=1.0, ok=True)
    p = stack.pick_pose(st, REF, SITE)
    out = stack.rz(1.0, (SITE["out_mm"], SITE["along_mm"]))
    assert (p.x, p.y) == pytest.approx((-958.0 - out[0], 58.0 - out[1]))
    assert p.z == SITE["pressed_z"] and p.conf == REF.conf            # touched height, not the depth reading
    assert sum(v * v for v in p.q) == pytest.approx(1.0, abs=1e-3)
    assert p.q == pytest.approx(stack.turn_z(REF.q, 1.0))
    lower = stack.Stone(-958.0, 58.0, 0.0, True, -240.0, -1, -242.0, 70.0, yaw=0.0, ok=True)
    assert stack.pick_pose(lower, REF, SITE).z == SITE["pressed_z"] - 78.0


def test_turn_and_offsets():
    assert stack.rz(90.0, (1.0, 0.0)) == pytest.approx((0.0, 1.0), abs=1e-9)
    assert stack.turn_z(stack.turn_z(REF.q, 37.0), -37.0) == pytest.approx(REF.q)
    assert stack.grip_yaws(2.0, True, False) == [2.0] and stack.grip_yaws(2.0, False, True) == [92.0, 272.0]
    t = stack.tool_xy((0.0, 0.0), 0.0, {"out_mm": 30.0, "along_mm": 4.0})
    assert tuple(t) == (-30.0, -4.0)
    cam = stack.camera_xy(t, 0.0, np.array([-18.0, -47.0, 125.0]))   # camera 125 mm out of the flange, 18 mm back along the row
    assert tuple(cam) == pytest.approx((95.0, -22.0))
    flipped = stack.camera_xy(stack.tool_xy((0.0, 0.0), 180.0, {"out_mm": 30.0, "along_mm": 4.0}), 180.0, np.array([-18.0, -47.0, 125.0]))
    assert tuple(flipped) == pytest.approx((-95.0, 22.0))            # turned gripper: the camera is on the other side


def test_grid_from_one_anchor_stone():
    a = stack.Stone(100.0, 200.0, 0.0, True, -164.0, 0, -164.0, 70.0)
    cells = {(c["i"], c["j"]): c for c in stack.grid_cells(a, along=(-1, 1), across=(-1, 1))}
    assert len(cells) == 9 and (cells[0, 0]["x"], cells[0, 0]["y"]) == (100.0, 200.0)
    assert (cells[1, 0]["x"], cells[1, 0]["y"]) == pytest.approx((100.0, 398.0))      # one stone further along its long side
    assert (cells[0, 1]["x"], cells[0, 1]["y"]) == pytest.approx((198.0, 200.0))      # one stone across
    turned = stack.Stone(0.0, 0.0, 90.0, True, -164.0, 0, -164.0, 70.0)
    c = {(c["i"], c["j"]): c for c in stack.grid_cells(turned, along=(0, 1), across=(0, 0))}[1, 0]
    assert (c["x"], c["y"]) == pytest.approx((-198.0, 0.0), abs=1e-6)


def synthetic(points):
    return stack.Scan(np.zeros((8, 8, 3), np.uint8), np.asarray(points, float), np.eye(3), np.zeros(3), np.eye(3),
                      np.zeros((4, 1)), np.zeros(3), (1, 0, 0, 0), np.array([-18.0, -47.0, 125.0]))


def test_depth_says_which_layer_each_grid_place_is_on():
    rng = np.random.default_rng(0)
    def top(cx, cy, z, n=400):
        return np.c_[rng.uniform(cx - 40, cx + 40, n), rng.uniform(cy - 90, cy + 90, n), z + rng.normal(0, 1.5, n)]
    pts = np.vstack([top(0, 0, -164), top(98, 0, -164 - 78), top(-98, 0, -164 + 78),
                     np.vstack([top(196, 0, -164, 200), top(196, 0, -164 - 78, 200)])])
    a = stack.Stone(0.0, 0.0, 0.0, True, -164.0, 0, -164.0, 70.0)
    occ = {c["j"]: c for c in stack.occupancy(synthetic(pts), stack.grid_cells(a, along=(0, 0), across=(-2, 2)), SITE)}
    assert (occ[0]["state"], occ[0]["layer"]) == ("stone", 0)
    assert (occ[1]["state"], occ[1]["layer"]) == ("stone", -1)       # a hole down to the next layer
    assert (occ[-1]["state"], occ[-1]["layer"]) == ("stone", 1)      # a stone lying on top
    assert occ[2]["state"] == "uneven" and occ[-2]["state"] == "unseen"


def test_real_scan_grid_sees_the_anchor_and_its_side_neighbours(close):
    st = stack.examine(close, cand(), {**SITE, "camera_room_mm": -50.0})
    occ = {(c["i"], c["j"]): c for c in stack.occupancy(close, stack.grid_cells(st, along=(0, 0), across=(-1, 1)), SITE)}
    assert all(occ[0, j]["state"] == "stone" and occ[0, j]["layer"] == 0 for j in (-1, 0, 1))


def test_search_refuses_when_no_stone_is_pickable_and_picks_when_one_is(far, close):
    said = []
    st, seen = stack.find_stone(far, lambda c: close, SITE, near=(-958.0, 58.0), tries=1, out=said.append)
    assert st is None and len(seen) == 1 and "rejected" in said[-1]
    st, _ = stack.find_stone(far, lambda c: close, {**SITE, "camera_room_mm": -50.0}, near=(-958.0, 58.0), tries=1, out=said.append)
    assert st is not None and st.ok and st.yaw == pytest.approx(st.angle)


def test_command_line_reads_a_scan(capsys, tmp_path):
    out = tmp_path / "view.jpg"
    assert stack.main(["read", "--scan", str(DATA / "scan2.npz"), "--handeye", str(HANDEYE), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "grid from the anchor stone" in text and out.stat().st_size > 10000
