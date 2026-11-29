"""run3's depth-first camera pick inside the 28 Nov pick-and-place process.

`run.py row PICK PLACE --pick-from-camera --picker depth-first` lays stones exactly like the taught row (press, suction
on, slow lift, held check, carry by turning joint 1, slow set-down, suction off only when seated), but before every
stone the wrist camera chooses which stone to pick:

1. joint move to the scan pose above the pile (default `pile_view`), overview photo with depth;
2. depth-first areas on the pile, closest to the robot first (depth_first3, frozen with run3);
3. close look: camera about 45 cm straight above the area, taught wrist orientation (no wrist turn);
4. the model outlines every stone; they are tried closest to the robot first until one passes the grip checks
   (cups, flatness, higher neighbour, camera room) - run3 stopped at the first refusal;
5. pick pose = taught orientation turned by the stone's angle, height from the touched reference plus whole layers.

Placing stays at the taught spots. Nothing here moves the arm down to a stone; run.py does that.
"""
from __future__ import annotations

import json
import math

import numpy as np
from pathlib import Path

from . import pile_model, stack
from .robot import Pose

SAFE_Z = 300.0   # tool z before any joint move toward the pile
MAX_LOOKS = 4           # close looks per pick at most (each one is a few seconds)
MAX_REACH_MM = 1300.0   # stone centre from the base: clean grabs down to tool x -1275 on 29 Nov; the 1072 mm hit was the wrist on a stack behind it, not reach
WRIST_CELL_MM = 20.0                              # wrist-side check: patch size
WRIST_ZONE_CELLS = (120 / 20) * (240 / 20)        # the zone is 120 mm deep (110-230 behind the tool) x 240 mm wide
WRIST_HIGH_CELLS = 4                              # this many higher patches (16 cm2) = something solid stands there
WRIST_MIN_SEEN = 0.6                              # share of the zone the depth must cover, else the pick is refused


def detector(kind: str = "depth-first"):
    """depth-first = run3's picker (DINO boxes + SAM 2 outlines); dino = run4's (DINO boxes + stack outline fit)."""
    if kind == "dino":
        import torch
        from .pile_dino import JohanDinoDetector
        return JohanDinoDetector("cuda" if torch.cuda.is_available() else None)
    from .depth_first3 import DepthFirstDetector
    return DepthFirstDetector()


def stone_poses(det, close) -> list:
    """Every complete, flat 195 x 95 stone the model outlines in the close view, closest to the robot first."""
    from . import depth_first3 as df
    P, uv = df.camera_points(close)
    if len(P) < 200:
        return []
    u = df.up_from_depth(P)
    top, _ = df.HeightMap(P, u).top_level()
    poses = []
    for s in df.stone_planes(det.model, close, P, uv, u):
        if "n" not in s or s["edge"] or s["fill"] < 0.85:
            continue
        if abs(s["length"] - df.L) > 25 or abs(s["width"] - df.W) > 15 or s["lean"] > 10 or s["tilt_up"] > 20:
            continue
        if s["height"] < top - 3 * df.H:                      # floor, not the pile
            continue
        cb = close.Rbc @ s["centre"] + close.tbc
        lb = close.Rbc @ s["long_dir"]
        yaw = (math.degrees(math.atan2(-lb[0], lb[1])) + 90) % 180 - 90
        poses.append(dict(centre_xy_mm=[float(cb[0]), float(cb[1])], top_z_mm=float(cb[2]), yaw_from_base_y_deg=float(yaw),
                          size_mm=[float(s["length"]), float(s["width"])], outline_iou=float(s["fill"])))
    # top layer first (a stone with a higher one beside it cannot be reached by the wrist), then closest to the robot
    poses.sort(key=lambda p: (-round(p["top_z_mm"] / stack.H), math.hypot(*p["centre_xy_mm"])))
    return poses


def sweep_blocked(close, st, s: dict, rise_mm: float = 25.0):
    """Something higher than the stone where the gripper sweeps down: past both short ends (the cup bracket reaches
    beyond them), beside both long sides, and under the camera. 29 Nov: a stone one layer up, end to end with the chosen
    one, stopped the arm 80 mm above the grab. Returns the reason, or None when the sweep is clear."""
    if getattr(close, "B", None) is None or not hasattr(st, "top_z"):
        return None                                   # no depth to judge (tests, replays without a scan)
    B = np.asarray(close.B, float)
    local = np.array(stack.rz(-st.yaw, (B[:, 0] - st.x, B[:, 1] - st.y))).T if B.ndim == 2 else None
    if local is None or len(B) < 50:
        return None
    a, l, z = local[:, 0], local[:, 1], B[:, 2]
    top = st.top_z
    end = (np.abs(l) >= stack.L / 2 + 3) & (np.abs(l) <= stack.L / 2 + 70) & (np.abs(a) <= 60)
    side = (np.abs(a) >= stack.W / 2 + 3) & (np.abs(a) <= stack.W / 2 + 60) & (np.abs(l) <= 110)
    zones = {"short end +": end & (l > 0), "short end -": end & (l < 0),      # each side on its own: a low
             "long side +": side & (a > 0), "long side -": side & (a < 0)}     # side must not hide a high one
    cam_in_tool = getattr(close, "cam_in_tool", None)
    if cam_in_tool is not None:
        tool = stack.tool_xy((st.x, st.y), st.yaw, s)
        cam = stack.camera_xy(tool, st.yaw, cam_in_tool)
        zones["camera"] = np.hypot(B[:, 0] - cam[0], B[:, 1] - cam[1]) <= 60
        # the robot's wrist body sits behind the flange, on the side opposite the camera, and reaches about 50 mm
        # below the flange: 29 Nov it hit a stone one layer up 140-170 mm out on that side, 80 mm above the grab
        u = (cam - tool) / max(np.linalg.norm(cam - tool), 1e-6)
        rel = B[:, :2] - tool
        back, sideways = -(rel @ u), np.abs(rel @ np.array([-u[1], u[0]]))
        zones["wrist side"] = (back >= 110) & (back <= 230) & (sideways <= 120)
        # 29 Nov 08:10: the wrist sat down on a stack a layer up that was outside the depth view; unseen is not free
        if zones["wrist side"].sum() < 30:
            return "the wrist side is outside the depth view: cannot tell whether a higher stone is there"
    for name, m in zones.items():
        # long sides and short ends: along and across the stone the gripper is only the two cups, inside the stone's
        # outline (photo 29 Nov 09:50), so a neighbour one layer up (78 mm) is clear; camera and wrist stay strict
        limit = top + (stack.H + 22 if name.startswith(("long side", "short end")) else rise_mm)
        if m.sum() >= 30 and np.percentile(z[m], 80) > limit:
            return f"something {np.percentile(z[m], 80) - top:.0f} mm higher at the {name}: the gripper would hit it"
    # the wrist is a rigid body: ONE solid higher patch stops it, and what the camera does not see is not free.
    # 29 Nov 09:10: a stack one layer up filled < 20 % of the seen wrist zone (80th percentile +24, limit 25) and the
    # rest of the zone was outside the depth view; the wrist housing landed on that stack.
    if "wrist side" in zones:
        m = zones["wrist side"]
        cells = {}
        across = rel[m] @ np.array([-u[1], u[0]])            # patches counted from the zone's own corner
        for cx, cy, cz in zip(np.clip(np.floor((back[m] - 110) / WRIST_CELL_MM), 0, 5).astype(int),
                              np.clip(np.floor((across + 120) / WRIST_CELL_MM), 0, 11).astype(int), z[m]):
            cells.setdefault((cx, cy), []).append(cz)
        meds = [float(np.median(v)) for v in cells.values() if len(v) >= 3]
        high = [v for v in meds if v > top + rise_mm]
        if len(high) >= WRIST_HIGH_CELLS:
            return (f"a patch {max(high) - top:.0f} mm higher at the wrist side ({len(high) * WRIST_CELL_MM ** 2 / 100:.0f} cm2): "
                    "the wrist would land on it")
        seen = len(meds) / WRIST_ZONE_CELLS
        if seen < WRIST_MIN_SEEN:
            return f"wrist side only {seen:.0%} seen by the camera: cannot tell if the wrist has room"
    return None


def turned(close, st, s: dict):
    """The same stone gripped the other way round (gripper turned 180 deg): camera and wrist swap sides. Returns the
    turned stone if its camera has room and its sweep is clear, else None. 29 Nov: on the stepped pile the higher row
    stood on the wrist side of almost every stone; 137 and 143 were taught by hand turned this way (28 Nov)."""
    import copy
    if getattr(close, "B", None) is None or getattr(close, "cam_in_tool", None) is None:
        return None
    t = copy.copy(st)
    t.checks = dict(getattr(st, "checks", {}))
    base = st.yaw if st.yaw is not None else stack.grip_yaws(st.angle, st.long_y, False)[0]
    t.yaw = (base + 180.0 + 180.0) % 360.0 - 180.0
    B = np.asarray(close.B, float)
    cam = stack.camera_xy(stack.tool_xy((t.x, t.y), t.yaw, s), t.yaw, close.cam_in_tool)
    under = stack._box_mask(B[:, :2], cam, (80, 80), t.yaw)
    if under.sum() < 15 or t.layer_z - np.percentile(B[under, 2], 95) < s["camera_room_mm"]:
        return None
    if sweep_blocked(close, t, s):
        return None
    t.ok, t.reason = True, ""
    t.checks["turned_180"] = True
    return t


def choose(det, close, s: dict, out=print, skip=()):
    """The closest stone that passes every grip check, or None. skip: (x, y) of stones not to take again."""
    if type(det).__name__ == "JohanDinoDetector":
        from . import pile_dino
        for st in pile_dino.stones(det.model, close, s, first_ok=True):
            out(f"  stone ({st.x:.0f}, {st.y:.0f}) top {st.top_z:.0f}, {math.hypot(st.x, st.y):.0f} mm from the base: "
                + ("OK" if st.ok else st.reason))
            if st.ok:
                return st
        return None
    for pose in stone_poses(det, close):
        if any(math.dist(pose["centre_xy_mm"], xy) < 60 for xy in skip):
            continue
        # a higher neighbour only matters where the gripper goes (short ends, camera, wrist, more than one layer at the
        # long sides): sweep_blocked checks that; the blanket ring check refused most of the pile on 29 Nov 09:45
        st = pile_model.qualify(close, pose, {**s, "higher_ring_check": False})
        x, y = pose["centre_xy_mm"]
        if st.ok and math.hypot(x, y) > MAX_REACH_MM:
            st.ok, st.reason = False, f"farther than {MAX_REACH_MM:.0f} mm from the base: too far out"
        off = pose["top_z_mm"] - (s["layer_top_z"] + st.layer * s["layer_pitch"])
        if st.ok and abs(off) > 20:      # lying between two layers: the layer-based press height would miss it
            st.ok, st.reason = False, f"top is {off:+.0f} mm off its layer (loose or tilted stone)"
        if st.ok:
            blocked = sweep_blocked(close, st, s)
            if blocked:
                st.ok, st.reason = False, blocked
        # turned grip: off by default until tried on the robot (the configuration is the taught one: joint 6 turns 180)
        if not st.ok and s.get("allow_turned", False) and ("wrist" in st.reason or "camera housing" in st.reason):
            st = turned(close, st, s) or st
        out(f"  stone ({x:.0f}, {y:.0f}) top {pose['top_z_mm']:.0f}, {math.hypot(x, y):.0f} mm from the base: "
            + (("OK, gripper turned 180 deg" if getattr(st, "checks", {}).get("turned_180") else "OK") if st.ok else st.reason))
        if st.ok:
            return st
    return None


def reference(store: dict, s: dict) -> Pose:
    r = store[s["ref_pose"]]
    return Pose(r["x"], r["y"], r["z"], tuple(r["q"]), tuple(r["conf"]))


def offline_pick(far, close, store: dict, s: dict | None = None, det=None, out=print):
    """Saved overview + close-up: the pick pose the live run would use, or None."""
    s = s or stack.site()
    st = choose(det or detector(), close, s, out)
    return stack.pick_pose(st, reference(store, s), s) if st is not None else None


def higher_spot(close, s: dict, cell: float = 30.0, min_cells: int = 8):
    """Where the highest layer in a close view is: (x, y, layer) of the middle of its patches, or None.
    Used when every stone in a close view was refused: the higher stone that blocks them is taken off first."""
    B = getattr(close, "B", None)
    if B is None or len(B) < 200:
        return None
    B = np.asarray(B, float)
    keys = np.floor(B[:, :2] / cell).astype(int)
    cells = {}
    for k, z in zip(map(tuple, keys), B[:, 2]):
        cells.setdefault(k, []).append(z)
    meds = {k: float(np.median(v)) for k, v in cells.items() if len(v) >= 5}
    if not meds:
        return None
    layer = {k: int(round((z - s["layer_top_z"]) / s["layer_pitch"])) for k, z in meds.items()}
    # only stone layers: a bucket or a person's arm on the pile is no stone to take (29 Nov: bucket on a stack)
    for top in sorted({lv for lv in layer.values() if lv <= 3}, reverse=True):
        ks = [k for k, lv in layer.items() if lv == top]
        if len(ks) >= min_cells:
            xy = (np.array(ks, float) + 0.5).mean(0) * cell
            return float(xy[0]), float(xy[1]), top
    return None


def camera_pick(robot, store: dict, save_dir: Path | None = None, s: dict | None = None, det=None, out=print,
                grab=None, scan_pose: str = "pile_view", tries: int = 2, box: dict | None = None, skip=(), look_at=None):
    """With the robot: overview at the scan pose, close looks above the nearest areas. Returns (pick Pose, Stone)
    or (None, None). Moves only to the scan pose and the close-look poses, never down to a stone."""
    s = s or stack.site()
    for name in (s["ref_pose"], scan_pose):
        if name not in store:
            raise SystemExit(f"taught pose '{name}' missing in the positions file")
    ref = reference(store, s)
    if grab is None:
        he = json.loads(stack.first_file(stack.HANDEYE_CANDIDATES).read_text())
        grab = lambda nm: stack.grab_scan(robot, s, he, nm, save_dir)  # noqa: E731
    det = det or detector()
    here = robot.pose()
    if here.z < SAFE_Z:      # a joint move from low over laid stones can dip and hit them (29 Nov 03:30 stop)
        out(f"straight up to z {SAFE_Z:.0f} first")
        robot.move(Pose(here.x, here.y, SAFE_Z, here.q, here.conf), speed=150, linear=True)
    out(f"scan pose '{scan_pose}' (joint move)")
    robot.move_joints(store[scan_pose]["joints"], speed=300)
    far = grab("far")
    if look_at is not None:     # operator aims the close look (29 Nov: take the higher stones off first)
        areas = [dict(x=float(look_at[0]), y=float(look_at[1]))]
        out(f"close look aimed by the operator at ({areas[0]['x']:.0f}, {areas[0]['y']:.0f})")
    else:
        areas = det.propose(far, s["layer_top_z"])               # closest to the robot first
        out(f"{len(areas)} flat areas on the pile")
    areas, extra, looked = list(areas[:tries]), 0, []
    while areas and len(looked) < MAX_LOOKS:
        area = areas.pop(0)
        if any(math.hypot(area["x"] - a, area["y"] - b) < 80 for a, b in looked):
            continue                                       # already seen from (almost) here
        looked.append((area["x"], area["y"]))
        look = stack.close_look_pose(dict(x=area["x"], y=area["y"], angle=0.0, long_y=True), ref, s, far.cam_in_tool)
        if box is not None and not all(box[k][0] <= getattr(look, k) <= box[k][1] for k in "xyz"):
            out(f"  close look ({look.x:.0f}, {look.y:.0f}, {look.z:.0f}) outside the workspace box: skipped")
            continue
        out(f"close look above ({area['x']:.0f}, {area['y']:.0f}): tool to ({look.x:.0f}, {look.y:.0f}, {look.z:.0f})")
        robot.move(look, speed=250, linear=True)
        close = grab(f"close_{area['x']:.0f}_{area['y']:.0f}")
        st = choose(det, close, s, out, skip)
        if st is None and extra == 0:
            # 29 Nov (Johan): when higher stones block every pick here, take the higher stone off first: look again,
            # centred on it, so it is fully seen and on the top layer of that view
            spot = higher_spot(close, s)
            if (spot is not None and math.hypot(spot[0] - area["x"], spot[1] - area["y"]) > 60
                    and math.hypot(spot[0], spot[1]) <= MAX_REACH_MM + 100):
                extra = 1
                out(f"  every stone here is blocked: look again at the higher stones around ({spot[0]:.0f}, {spot[1]:.0f}), "
                    f"layer {spot[2]:+d}")
                areas.insert(0, dict(x=spot[0], y=spot[1]))
        if st is None and len(looked) == 1:
            # a close look is a few seconds: also look 20 cm to each side of the first area (Johan, 29 Nov)
            for dx, dy in ((0.0, -200.0), (0.0, 200.0), (-150.0, 0.0)):
                nx, ny = area["x"] + dx, area["y"] + dy
                if math.hypot(nx, ny) <= MAX_REACH_MM:
                    areas.append(dict(x=nx, y=ny))
        if st is not None:
            pk = stack.pick_pose(st, ref, s)
            out(f"pick: stone ({st.x:.0f}, {st.y:.0f}), tool pressed at ({pk.x:.0f}, {pk.y:.0f}, {pk.z:.0f}), "
                f"turned {st.yaw:.1f} deg")
            if getattr(st, "checks", {}).get("turned_180"):
                # turn the wrist up here, straight above the stone, not low over the pile during the carry
                here = robot.pose()
                out("  gripper turned 180 deg: turning it high above the stone first")
                robot.move(Pose(pk.x, pk.y, here.z, pk.q, pk.conf), speed=60, linear=True)
            return pk, st
    return None, None
