"""Read the stone stack with the wrist camera and choose a stone to pick. Placing does not use this.

The stack changes (other teams take stones, layers have holes), so the pick position cannot be fixed. Idea:

    far scan   2D outlines give candidate stones in the robot's base frame (positions only; depth from 1 m
               read up to 60 mm wrong on 28 Nov, so no heights are taken from it)
    close scan camera about 0.5 m above one candidate: the DEPTH camera says which layer the stone is on (snapped
               to the known 78 mm layer pitch), whether its top is flat and complete, whether something higher
               stands next to it, and whether the camera housing has room beside it; the 2D outline at that
               height gives the centre (about +-2 mm across, +-3 mm along) and the angle
    pick pose  taught orientation turned by the stone's angle, tool xy from the stone centre and the gripper
               offsets, pressed height from a TOUCHED reference height plus whole layers

Everything measured by the camera goes through the hand-eye calibration file, so a new calibration changes the
result without any other edit. Taught poses do not depend on it.

    python3 scripts/stack.py read  --scan close.npz                      what the depth camera sees in one scan
    python3 scripts/stack.py read  --scan far.npz --far                  candidate stones in a far scan
    python3 scripts/stack.py find  --far far.npz --close close.npz       offline: choose a stone, print the pick pose
    python3 scripts/stack.py find  --real                                scan with the robot, print the pick pose
                                                                         (moves the arm to the scan poses; asks first)
The row command can use it per stone:  python3 scripts/paving.py row <pick> <place> ... --pick-from-camera

A scan is <name>.npz (P: depth points in the colour camera's frame, metres; tool: tool0 xyz in mm; q: tool0
quaternion w,x,y,z) with the 2D picture next to it as <name>.png or .jpg.

Site numbers live in data/site/stack.json (see SITE below for the defaults from 28 Nov). NOT verified on the
robot yet: the camera-room rule, the layer snapping, and along_mm = 0 (measure it with a ruler on a held stone).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .config import DATA, POSITIONS, REPO, RUNS, WRIST_PORT_2D, WRIST_PORT_3D
from .robot import Pose

L, W, H = 195.0, 95.0, 78.0
SITE_FILE = DATA / "site" / "stack.json"
HANDEYE_CANDIDATES = [DATA / "site" / "handeye.json", REPO / "calibration/handeye.json"]
LENS_INFO_CANDIDATES = [DATA / "site" / "o3r_port0_rgb_info.json", REPO / "calibration/o3r_port0_rgb_info.json"]
SITE = {
    "layer_top_z": -164.0,     # base z of a stone top on the reference layer, as the CLOSE depth scan reads it
    "pressed_z": -119.0,       # tool z that gripped on that layer (hand-pressed -115..-121 on 28 Nov)
    "layer_pitch": H,          # one layer lower or higher
    "out_mm": 30.0,            # stone centre lies this far out of the flange (tool z) ...
    "along_mm": 0.0,           # ... and this far along the gripper row (tool x). Unmeasured: 0 = cups centred
    "ref_pose": "row_pick",    # taught pose that gives the gripper orientation: tool x along the stone's long side
    "scan_pose": "grab_start",  # taught pose high above the stack for the far scan
    "close_tool_z_above_top": 554.0,   # tool z for the close look = layer top + this (camera about 0.5 m above)
    "camera_room_mm": 30.0,    # the surface under the camera housing must be this much lower than the stone top
    "camera_ip": "192.168.0.69", "port_2d": WRIST_PORT_2D, "port_3d": WRIST_PORT_3D,
}


def site(path: Path = SITE_FILE) -> dict:
    s = dict(SITE)
    if path.is_file():
        s.update(json.loads(path.read_text()))
    return s


# ---------------------------------------------------------------- geometry helpers
def quat_to_R(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def turn_z(q, deg: float) -> tuple:
    """Quaternion (w, x, y, z) turned by deg about the base z axis."""
    h = math.radians(deg) / 2
    w2, z2 = math.cos(h), math.sin(h)
    w, x, y, z = q
    return (w2 * w - z2 * z, w2 * x - z2 * y, w2 * y + z2 * x, w2 * z + z2 * w)


def rz(deg: float, v) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def first_file(paths) -> Path:
    for p in paths:
        if Path(p).is_file():
            return Path(p)
    raise SystemExit(f"none of these files exist: {', '.join(str(p) for p in paths)}")


def live_handeye_path() -> Path:
    """Use a newer hand-eye solve from this checkout, ordered by capture time."""
    site_path, *solver_paths = HANDEYE_CANDIDATES
    if not solver_paths or not solver_paths[0].is_file():
        return site_path
    solver_path = solver_paths[0]

    def capture_time(path):
        calibration = json.loads(path.read_bytes())
        if not isinstance(calibration, dict):
            raise ValueError(f"expected a wrist calibration object in {path}")
        try:
            return time.strptime(calibration.get("run"), "%Y%m%d-%H%M%S")
        except (TypeError, ValueError):
            return None

    solved = capture_time(solver_path)
    if solved is None:
        return site_path
    if site_path.is_file():
        installed = capture_time(site_path)
        return solver_path if installed is not None and solved > installed else site_path

    run_name = time.strftime("%Y%m%d-%H%M%S", solved)
    samples = solver_path.parent.parent / "data" / "handeye" / run_name / "samples.json"
    return solver_path if samples.is_file() else site_path


# ---------------------------------------------------------------- scans
@dataclass
class Scan:
    img: np.ndarray            # 2D picture (BGR)
    B: np.ndarray              # depth points in the base frame, mm (N x 3)
    Rbc: np.ndarray            # camera -> base rotation
    tbc: np.ndarray            # camera position in base, mm
    K: np.ndarray
    D: np.ndarray
    tool: np.ndarray           # tool0 xyz at the scan, mm
    q: tuple
    cam_in_tool: np.ndarray    # camera position in tool0, mm
    name: str = ""
    raw_B: np.ndarray | None = field(default=None, repr=False)


def make_scan(img, P_cam_m, tool_mm, q, handeye: dict, name="") -> Scan:
    Rc, tc = np.array(handeye["T_tool0_cam"]["R"]), np.array(handeye["T_tool0_cam"]["t_m"]) * 1000
    K, D = np.array(handeye["lens_fisheye"]["K"]), np.array(handeye["lens_fisheye"]["D"], float).reshape(4, 1)
    Rt, tt = quat_to_R(q), np.asarray(tool_mm, float)
    Rbc, tbc = Rt @ Rc, Rt @ tc + tt
    raw_B = (np.asarray(P_cam_m, float) * 1000) @ Rbc.T + tbc
    return Scan(img, clean_depth(raw_B), Rbc, tbc, K, D, tt, tuple(float(v) for v in q), tc, name, raw_B)


def clean_depth(B, cell=20.0, keep_mm=25.0):
    """Drops depth points that disagree with their 20 mm patch. The wrist O3R222 returns 5-20 % readings
    100-250 mm too high (a ring 20-28 deg off its axis, 29 Nov live pile); they made flat stones look tilted and
    invented higher neighbours. A patch's median is the real surface while most points in it are right."""
    B = np.asarray(B, float)
    B = B[np.isfinite(B).all(axis=1)]
    if len(B) < 50:
        return B
    return B[depth_patch_inliers(B, cell, keep_mm)]


def depth_patch_inliers(points, cell, keep_mm, min_samples=1, min_fraction=0.0):
    """Flag deviations from a patch median only when the patch has enough consistent samples."""
    if not len(points):
        return np.ones(0, dtype=bool)
    keys = np.floor(points[:, :2] / cell).astype(np.int64)
    key = keys[:, 0] * 1_000_003 + keys[:, 1]
    order = np.argsort(key, kind="stable")
    k, z = key[order], points[order, 2]
    cut = np.flatnonzero(np.diff(k)) + 1
    keep = np.ones(len(k), dtype=bool)
    for a, b in zip(np.r_[0, cut], np.r_[cut, len(k)]):
        if b - a < min_samples:
            continue
        inliers = np.abs(z[a:b] - np.median(z[a:b])) <= keep_mm
        if min_fraction == 0.0 or np.count_nonzero(inliers) >= min_fraction * (b - a):
            keep[order[a:b]] = inliers
    return keep


def load_scan(npz: Path, handeye_path: Path | None = None) -> Scan:
    import cv2
    npz = Path(npz)
    s = np.load(npz)
    pic = next((p for p in (npz.with_suffix(".png"), npz.with_suffix(".jpg")) if p.is_file()), None)
    if pic is None:
        raise SystemExit(f"no picture next to {npz} (.png or .jpg)")
    he = json.loads(Path(handeye_path or first_file(HANDEYE_CANDIDATES)).read_text())
    return make_scan(cv2.imread(str(pic)), s["P"], s["tool"], s["q"], he, npz.stem)


def top_view(scan: Scan, z: float, x0: float, x1: float, y0: float, y1: float, mm: float = 1.0) -> np.ndarray:
    """The 2D picture warped onto the horizontal plane at height z: column = base x, row = base y, mm per pixel.
    Only true for things AT that height."""
    import cv2
    xs, ys = np.arange(x0, x1, mm), np.arange(y0, y1, mm)
    X, Y = np.meshgrid(xs, ys)
    pc = (np.stack([X, Y, np.full_like(X, z)], -1).reshape(-1, 3) - scan.tbc) @ scan.Rbc
    uv = cv2.fisheye.projectPoints(pc.reshape(-1, 1, 3).astype(np.float64), np.zeros(3), np.zeros(3), scan.K, scan.D)[0]
    uv = uv.reshape(len(ys), len(xs), 2).astype(np.float32)
    uv[(pc[:, 2] <= 0).reshape(len(ys), len(xs))] = -1
    return cv2.remap(scan.img, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)


# ---------------------------------------------------------------- stone outlines in a top view
def edge_map(img_1mm: np.ndarray) -> np.ndarray:
    import cv2
    g = cv2.GaussianBlur(cv2.cvtColor(img_1mm, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))   # dark joints
    e = bh.astype(np.float32) + 0.5 * cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return cv2.GaussianBlur(e, (0, 0), 2.0)


def outline_kernel(angle_deg: float, long_y: bool = True, t: int = 5) -> np.ndarray:
    """A 195 x 95 outline (1 mm/px), positive on the border and slightly negative inside."""
    import cv2
    l, w = (L, W) if long_y else (W, L)
    n = int(math.hypot(L, W)) + 21
    c = (n / 2, n / 2)
    out, inner = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    cv2.polylines(out, [cv2.boxPoints((c, (w, l), angle_deg)).astype(np.int32)], True, 1.0, t)
    cv2.fillPoly(inner, [cv2.boxPoints((c, (w - 3 * t, l - 3 * t), angle_deg)).astype(np.int32)], 1.0)
    return out / out.sum() - 0.6 * inner / inner.sum()


def fit_outline(scan: Scan, centre, z: float, long_y: bool = True, search: int = 60, angles=None) -> dict:
    """Best 195 x 95 outline near `centre` on the plane z: centre (mm), angle (deg), score."""
    import cv2
    angles = np.arange(-6, 6.01, 0.25) if angles is None else angles
    half = (160 + search, 200 + search)
    x0, y0 = centre[0] - half[0], centre[1] - half[1]
    e = edge_map(top_view(scan, z, x0, centre[0] + half[0], y0, centre[1] + half[1], 1.0))
    cy, cx = e.shape[0] // 2, e.shape[1] // 2
    best = None
    for a in angles:
        r = cv2.filter2D(e, cv2.CV_32F, outline_kernel(float(a), long_y))
        win = r[cy - search:cy + search + 1, cx - search:cx + search + 1]
        i = np.unravel_index(np.argmax(win), win.shape)
        if best is None or win[i] > best["score"]:
            best = {"score": float(win[i]), "angle": float(a), "x": float(x0 + cx - search + i[1]),
                    "y": float(y0 + cy - search + i[0]), "long_y": long_y}
    return best


def far_candidates(scan: Scan, z: float, max_n: int = 12, min_sep: float = 70.0) -> list:
    """Candidate stones in a far scan: outline peaks on the plane z over the area the depth camera covers.
    Positions only (up to about 25 mm off for a stone one layer away from z); the close scan decides."""
    import cv2
    B = scan.B
    hi = B[B[:, 2] > z - 1.6 * H]                       # anything from about two layers below z upward
    if len(hi) < 200:
        return []
    x0, x1 = np.percentile(hi[:, 0], [1, 99]) + np.array([-60, 60])
    y0, y1 = np.percentile(hi[:, 1], [1, 99]) + np.array([-60, 60])
    e = edge_map(top_view(scan, z, x0, x1, y0, y1, 1.0))
    cover = np.zeros(e.shape, np.uint8)                 # where depth saw the stack
    c, r = (hi[:, 0] - x0).astype(int), (hi[:, 1] - y0).astype(int)
    ok = (c >= 0) & (c < e.shape[1]) & (r >= 0) & (r < e.shape[0])
    cover[r[ok], c[ok]] = 1
    cover = cv2.dilate(cover, np.ones((25, 25), np.uint8))
    out = []
    for long_y in (True, False):
        stack = [(cv2.filter2D(e, cv2.CV_32F, outline_kernel(float(a), long_y, t=7)), float(a)) for a in range(-6, 7, 2)]
        best = np.max([s[0] for s in stack], axis=0)
        arg = np.argmax([s[0] for s in stack], axis=0)
        peaks = (best == cv2.dilate(best, np.ones((61, 61), np.uint8))) & (best > np.percentile(best, 97)) & (cover > 0)
        for rr, cc in zip(*np.nonzero(peaks)):
            l, w = (L, W) if long_y else (W, L)
            m = np.zeros(e.shape, np.uint8)
            cv2.fillPoly(m, [cv2.boxPoints(((float(cc), float(rr)), (w, l), stack[arg[rr, cc]][1])).astype(np.int32)], 1)
            if cover[m > 0].mean() < 0.8:               # the whole footprint must lie on the stack
                continue
            out.append({"x": float(x0 + cc), "y": float(y0 + rr), "angle": stack[arg[rr, cc]][1], "long_y": long_y,
                        "score": float(best[rr, cc])})
    out.sort(key=lambda d: -d["score"])
    kept = []
    for d in out:
        if all(math.hypot(d["x"] - k["x"], d["y"] - k["y"]) > min_sep for k in kept):
            kept.append(d)
    return kept[:max_n]


# ---------------------------------------------------------------- what the depth camera says about one stone
def _box_mask(pts_xy, centre, size_xy, angle_deg) -> np.ndarray:
    """Points inside a rectangle (size along base x, y before turning by angle about its centre)."""
    d = np.asarray(pts_xy, float) - np.asarray(centre, float)
    u = rz(-angle_deg, d.T)
    return (np.abs(u[0]) <= size_xy[0] / 2) & (np.abs(u[1]) <= size_xy[1] / 2)


@dataclass
class Stone:
    x: float
    y: float
    angle: float               # deg, long side against base y (long_y) or base x
    long_y: bool
    top_z: float               # depth median on the stone top (close scan)
    layer: int                 # 0 = reference layer, +1 = one layer higher, -1 = one lower
    layer_z: float             # top height snapped to the layer pitch
    score: float
    yaw: float | None = None   # gripper turn about base z chosen for the pick
    ok: bool = False
    reason: str = ""
    checks: dict = field(default_factory=dict)


def grip_yaws(stone_angle: float, long_y: bool, allow_flip: bool) -> list:
    base = stone_angle if long_y else stone_angle + 90.0
    return [base, base + 180.0] if allow_flip else [base]


def tool_xy(centre, yaw: float, s: dict) -> np.ndarray:
    return np.asarray(centre, float) - rz(yaw, (s["out_mm"], s["along_mm"]))


def camera_xy(tool, yaw: float, cam_in_tool) -> np.ndarray:
    """Camera position over the ground for the taught pick orientation turned by yaw (tool z = base x, tool x = base y)."""
    return np.asarray(tool, float) + rz(yaw, (cam_in_tool[2], cam_in_tool[0]))


def examine(scan: Scan, cand: dict, s: dict, allow_flip: bool = False, min_score: float = 40.0) -> Stone:
    """Close-scan verdict on one candidate. Uses depth for layer, flatness, completeness, neighbours and camera room."""
    B = scan.B
    xy = B[:, :2]
    size = (W, L) if cand["long_y"] else (L, W)
    inner = (size[0] - 30, size[1] - 30)
    on = _box_mask(xy, (cand["x"], cand["y"]), inner, cand["angle"])
    st = Stone(cand["x"], cand["y"], cand["angle"], cand["long_y"], float("nan"), 0, float("nan"), cand.get("score", 0.0))
    if on.sum() < 50:
        st.reason = f"only {int(on.sum())} depth points on the stone (need 50): not in the close view"
        return st
    z = float(np.median(B[on, 2]))
    k = int(round((z - s["layer_top_z"]) / s["layer_pitch"]))
    layer_z = s["layer_top_z"] + k * s["layer_pitch"]
    st.top_z, st.layer, st.layer_z = z, k, layer_z
    st.checks["depth_points"] = int(on.sum())
    st.checks["off_layer_mm"] = round(z - layer_z, 1)
    if abs(z - layer_z) > 20:
        st.reason = f"top at {z:.0f} is {z - layer_z:+.0f} mm off the nearest layer height ({layer_z:.0f}): not a stone lying flat on a layer"
        return st
    f = fit_outline(scan, (cand["x"], cand["y"]), layer_z, cand["long_y"])
    st.x, st.y, st.angle, st.score = f["x"], f["y"], f["angle"], f["score"]
    return check_grip(scan, st, s, allow_flip, min_score)


def _higher_share(P, z_limit, cell=15.0, min_points=3):
    """Share of 15 mm patches (with enough depth) whose median is above z_limit. Judging patches by their median
    ignores the mixed readings at stone joints, which reach 150-200 mm off on every side (29 Nov live pile)."""
    keys = np.floor(P[:, :2] / cell).astype(np.int64)
    key = keys[:, 0] * 1_000_003 + keys[:, 1]
    order = np.argsort(key, kind="stable")
    k, z = key[order], P[order, 2]
    cut = np.flatnonzero(np.diff(k)) + 1
    meds = [np.median(z[a:b]) for a, b in zip(np.r_[0, cut], np.r_[cut, len(k)]) if b - a >= min_points]
    return float(np.mean(np.array(meds) > z_limit)) if meds else 0.0


def check_grip(scan, st, s, allow_flip=False, min_score=40.0):
    """Check an already localized face without moving its centre or changing its heading."""
    B = scan.B
    xy = B[:, :2]
    size = (W, L) if st.long_y else (L, W)
    inner = (size[0] - 30, size[1] - 30)
    layer_z = st.layer_z
    on = _box_mask(xy, (st.x, st.y), inner, st.angle)
    zs = B[on, 2]
    if len(zs) < 50:
        st.reason = "insufficient close depth on the fitted face"
        return st
    # 80/20 and an inlier plane: the wrist depth has ~10% stray points at stone joints (29 Nov live pile)
    spread = float(np.subtract(*np.percentile(zs, [80, 20])))
    near = np.abs(zs - np.median(zs)) < 15.0
    A = np.c_[B[on, 0] - st.x, B[on, 1] - st.y, np.ones(on.sum())]
    slope = np.linalg.lstsq(A[near], zs[near], rcond=None)[0]
    tilt = math.degrees(math.atan(math.hypot(slope[0], slope[1])))
    cells = np.floor((B[on, :2] - [st.x, st.y]) / 15.0).astype(int)
    good = cells[np.abs(zs - np.median(zs)) < 15]
    cover = len({tuple(c) for c in good}) / max(1.0, (inner[0] / 15.0) * (inner[1] / 15.0))
    ring = _box_mask(xy, (st.x, st.y), (size[0] + 70, size[1] + 70), st.angle) & ~_box_mask(xy, (st.x, st.y), (size[0] + 10, size[1] + 10), st.angle)
    higher = _higher_share(B[ring], layer_z + 25) if ring.sum() > 30 else 0.0
    st.checks.update(spread_mm=round(spread, 1), tilt_deg=round(tilt, 1), cover=round(min(cover, 1.0), 2),
                     higher_next_to_it=round(higher, 2), outline_score=round(st.score, 1))
    if st.score < min_score:
        st.reason = f"outline score {st.score:.0f} below {min_score:.0f}: no clear 195 x 95 stone here"
    elif cover < 0.6:
        st.reason = f"top only {cover:.0%} seen at one height: outside the close view, partly hidden or broken"
    elif spread > 12 or (tilt > 4 and spread > 5):     # 29 Nov: flat stones (spread 3 mm) read 4.0-4.3 deg
        st.reason = f"top not flat (spread {spread:.0f} mm, tilt {tilt:.1f} deg)"
    elif higher > 0.08 and s.get("higher_ring_check", True):   # pick3 checks where the gripper really goes instead
        st.reason = "something higher stands right next to it"
    if st.reason:
        return st
    rooms = {}
    for yaw in grip_yaws(st.angle, st.long_y, allow_flip):
        cam = camera_xy(tool_xy((st.x, st.y), yaw, s), yaw, scan.cam_in_tool)
        under = _box_mask(xy, cam, (80, 80), yaw)
        if under.sum() < 15:
            rooms[yaw] = None
            continue
        rooms[yaw] = round(float(layer_z - np.percentile(B[under, 2], 95)), 1)      # how much lower the surface under the camera is
    st.checks["camera_room_mm"] = {f"{k:.0f}": v for k, v in rooms.items()}
    fits = [y for y, r in rooms.items() if r is not None and r >= s["camera_room_mm"]]
    if not fits:
        known = [r for r in rooms.values() if r is not None]
        st.reason = ("no depth under the camera position: cannot tell if the camera has room" if not known else
                     f"camera housing has no room next to this stone (surface under it only {max(known):.0f} mm lower, "
                     f"need {s['camera_room_mm']:.0f}): pick a stone with a free or lower long side")
        return st
    st.yaw, st.ok = float(fits[0]), True
    return st


# ---------------------------------------------------------------- one anchor stone, the rest from the brick size
def grid_cells(anchor: Stone, along=(-2, 2), across=(-3, 3), joint: float = 3.0) -> list:
    """Places of the neighbouring stones in the same layer, from ONE located stone and the known brick size.
    Cell (i, j): i steps of 198 mm along the stone's long side, j steps of 98 mm across it. Stones packed in
    straight rows only (the stack as it stood on 28 Nov); a half-brick bond between rows shifts every second
    row, so check each cell with occupancy() before trusting it."""
    step_along, step_across = L + joint, W + joint
    ua = rz(anchor.angle, (0.0, 1.0)) if anchor.long_y else rz(anchor.angle, (1.0, 0.0))     # along the long side
    uc = rz(anchor.angle, (1.0, 0.0)) if anchor.long_y else rz(anchor.angle, (0.0, 1.0))     # across it
    cells = []
    for i in range(along[0], along[1] + 1):
        for j in range(across[0], across[1] + 1):
            c = np.array([anchor.x, anchor.y]) + i * step_along * ua + j * step_across * uc
            cells.append({"i": i, "j": j, "x": float(c[0]), "y": float(c[1]), "angle": anchor.angle, "long_y": anchor.long_y})
    return cells


def occupancy(scan: Scan, cells: list, s: dict, min_points: int = 40) -> list:
    """What the depth camera sees in each grid cell: which layer the surface is on, relative to the reference layer.
    state: "stone" (flat top on a layer), "uneven" (two heights in the cell: a shifted stone or an edge), or
    "unseen" (too few depth points). layer 0 = reference layer, -1 = one layer lower (a hole down to the next
    layer), and so on. The top layer is the cells with the highest layer number."""
    B = scan.B
    out = []
    for c in cells:
        size = (W - 30, L - 30) if c["long_y"] else (L - 30, W - 30)
        m = _box_mask(B[:, :2], (c["x"], c["y"]), size, c["angle"])
        d = dict(c)
        if m.sum() < min_points:
            d.update(state="unseen", layer=None, top_z=None, points=int(m.sum()))
        else:
            z = float(np.median(B[m, 2]))
            spread = float(np.subtract(*np.percentile(B[m, 2], [90, 10])))
            d.update(state="stone" if spread <= 15 else "uneven", layer=int(round((z - s["layer_top_z"]) / s["layer_pitch"])),
                     top_z=round(z, 1), spread_mm=round(spread, 1), points=int(m.sum()))
        out.append(d)
    return out


def pick_pose(st: Stone, ref: Pose, s: dict) -> Pose:
    """Tool pose PRESSED on the stone: taught orientation turned by the stone's angle; height from the touched
    reference plus whole layers (the depth reading itself is not added)."""
    t = tool_xy((st.x, st.y), st.yaw, s)
    return Pose(float(t[0]), float(t[1]), s["pressed_z"] + st.layer * s["layer_pitch"], turn_z(ref.q, st.yaw), ref.conf)


def close_look_pose(cand: dict, ref: Pose, s: dict, cam_in_tool) -> Pose:
    """Tool pose that puts the camera straight above the candidate for the close scan."""
    yaw = grip_yaws(cand["angle"], cand["long_y"], False)[0]
    t = np.array([cand["x"], cand["y"]]) - rz(yaw, (cam_in_tool[2], cam_in_tool[0]))
    return Pose(float(t[0]), float(t[1]), s["layer_top_z"] + s["close_tool_z_above_top"], turn_z(ref.q, yaw), ref.conf)


def order_candidates(cands: list, near=None) -> list:
    if near is not None:
        return sorted(cands, key=lambda d: math.hypot(d["x"] - near[0], d["y"] - near[1]))
    return cands


def annotate(scan: Scan, stones: list, z: float, path: Path) -> None:
    """Top view with every examined stone drawn: green = pick this, orange = rejected (number = list index)."""
    import cv2
    xs = [st.x for st in stones] or [scan.tool[0]]
    ys = [st.y for st in stones] or [scan.tool[1]]
    x0, x1, y0, y1 = min(xs) - 260, max(xs) + 260, min(ys) - 300, max(ys) + 300
    img = top_view(scan, z, x0, x1, y0, y1, 1.0)
    for i, st in enumerate(stones):
        size = (W, L) if st.long_y else (L, W)
        col = (0, 220, 0) if st.ok else (0, 140, 255)
        box = cv2.boxPoints(((st.x - x0, st.y - y0), size, st.angle)).astype(np.int32)
        cv2.polylines(img, [box], True, col, 2)
        cv2.putText(img, str(i), (int(st.x - x0) - 6, int(st.y - y0) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


# ---------------------------------------------------------------- camera (lazy: only on the computer at the robot)
def colour_points(xyz, dist, lens_info=None):
    """Convert one O3R depth capture to the calibrated colour camera frame (metres)."""
    import cv2
    e = json.loads((lens_info or first_file(LENS_INFO_CANDIDATES)).read_text())["extrinsic_optic_to_user"]     # 3D points -> colour camera frame
    Re = cv2.Rodrigues(np.array([e["rot_x"], e["rot_y"], e["rot_z"]]))[0]
    return (xyz[dist > 0.05].reshape(-1, 3) - np.array([e["trans_x"], e["trans_y"], e["trans_z"]])) @ Re


def grab_scan(robot, s: dict, handeye: dict, name="scan", save_dir: Path | None = None,
              *, fixed_pose: Pose | None = None, lens_info: Path | None = None) -> Scan:
    """One 2D picture and one depth frame from the wrist head, with the robot pose read at that moment."""
    import cv2
    from ifm3dpy.device import O3R
    from ifm3dpy.framegrabber import FrameGrabber, buffer_id

    def frame(o3r, port, buffers):
        fg = FrameGrabber(o3r, pcic_port=o3r.port(port).pcic_port)
        fg.start(buffers)
        try:
            for _ in range(3):
                ok, f = fg.wait_for_frame().wait_for(3000)
                if not ok:
                    raise RuntimeError(f"no frame from {port}")
        finally:
            fg.stop()
        return f

    time.sleep(0.8)                                            # let the arm settle
    p = fixed_pose if fixed_pose is not None else robot.pose()
    o3r = O3R(s["camera_ip"])
    img = cv2.imdecode(np.asarray(frame(o3r, s["port_2d"], [buffer_id.JPEG_IMAGE]).get_buffer(buffer_id.JPEG_IMAGE), dtype=np.uint8), cv2.IMREAD_COLOR)
    f3 = frame(o3r, s["port_3d"], [buffer_id.XYZ, buffer_id.RADIAL_DISTANCE_IMAGE])
    xyz = np.asarray(f3.get_buffer(buffer_id.XYZ), dtype=np.float32)
    dist = np.asarray(f3.get_buffer(buffer_id.RADIAL_DISTANCE_IMAGE), dtype=np.float32)
    P = colour_points(xyz, dist, lens_info)
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_dir / f"{name}.png"), img)
        np.savez_compressed(save_dir / f"{name}.npz", P=P, tool=np.array([p.x, p.y, p.z]), q=np.array(p.q))
    return make_scan(img, P, (p.x, p.y, p.z), p.q, handeye, name)


# ---------------------------------------------------------------- the search: far scan, then close looks
def find_stone(far: Scan, close_for, s: dict, near=None, allow_flip=False, tries: int = 3, out=print):
    """close_for(candidate) -> Scan taken above that candidate. Returns (stone or None, everything examined)."""
    cands = order_candidates(far_candidates(far, s["layer_top_z"]), near)
    out(f"far scan: {len(cands)} candidate stones" + (f", nearest to ({near[0]:.0f}, {near[1]:.0f}) first" if near is not None else ""))
    seen = []
    for cand in cands[:tries]:
        st = examine(close_for(cand), cand, s, allow_flip)
        seen.append(st)
        if st.ok:
            out(f"  stone at ({st.x:.0f}, {st.y:.0f}), angle {st.angle:+.1f}, layer {st.layer:+d} (top {st.top_z:.0f}): PICK, checks {st.checks}")
            return st, seen
        out(f"  candidate at ({cand['x']:.0f}, {cand['y']:.0f}): rejected, {st.reason}")
    return None, seen


def camera_pick(robot, s: dict | None = None, store: dict | None = None, near=None, allow_flip=False, confirm=None,
                out=print, save_dir: Path | None = None, grab=None, tries: int = 3):
    """With the robot: far scan at the taught scan pose, close looks, returns (pick Pose, Stone) or (None, None).
    Moves the arm to the scan poses only; it never goes down to a stone."""
    s = s or site()
    store = store if store is not None else json.loads(POSITIONS.read_text())
    for name in (s["ref_pose"], s["scan_pose"]):
        if name not in store:
            raise SystemExit(f"taught pose '{name}' missing in the positions file")
    r = store[s["ref_pose"]]
    ref = Pose(r["x"], r["y"], r["z"], tuple(r["q"]), tuple(r["conf"]))
    he = json.loads(first_file(HANDEYE_CANDIDATES).read_text())
    grab = grab or (lambda nm: grab_scan(robot, s, he, nm, save_dir))
    if confirm is not None and not confirm(f"swing to the scan pose '{s['scan_pose']}' above the stack: area clear? [y/N] "):
        return None, None
    robot.move_joints(store[s["scan_pose"]]["joints"], speed=60)
    far = grab("far")

    def close_for(cand):
        p = close_look_pose(cand, ref, s, far.cam_in_tool)
        robot.move(p, speed=40, linear=True)
        return grab(f"close_{cand['x']:.0f}_{cand['y']:.0f}")

    st, seen = find_stone(far, close_for, s, near, allow_flip, tries, out)
    if save_dir is not None and seen:
        annotate(far, seen, s["layer_top_z"], save_dir / "stones.jpg")
        (save_dir / "stones.json").write_text(json.dumps([asdict(x) for x in seen], indent=1))
    return (pick_pose(st, ref, s), st) if st is not None else (None, None)


# ---------------------------------------------------------------- command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stack", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rd = sub.add_parser("read", help="what one saved scan shows")
    rd.add_argument("--scan", type=Path, required=True)
    rd.add_argument("--far", action="store_true", help="treat it as a far scan: list outline candidates only")
    rd.add_argument("--out", type=Path, help="write an annotated top view here")
    fd = sub.add_parser("find", help="choose a stone and print its pick pose")
    fd.add_argument("--far", type=Path, help="saved far scan (offline)")
    fd.add_argument("--close", type=Path, help="saved close scan used for every candidate (offline)")
    fd.add_argument("--real", action="store_true", help="scan with the robot and camera; moves to the scan poses, asks first")
    fd.add_argument("--near", nargs=2, type=float, metavar=("X", "Y"), help="prefer the stone nearest to this base position")
    fd.add_argument("--allow-flip", action="store_true", help="also try the gripper turned 180 deg (camera on the other side)")
    for p in (rd, fd):
        p.add_argument("--handeye", type=Path)
        p.add_argument("--positions", type=Path, default=POSITIONS)
    a = ap.parse_args(argv)
    s = site()
    if a.cmd == "read":
        sc = load_scan(a.scan, a.handeye)
        cands = far_candidates(sc, s["layer_top_z"])
        print(f"{a.scan.name}: tool at ({sc.tool[0]:.0f}, {sc.tool[1]:.0f}, {sc.tool[2]:.0f}), {len(sc.B)} depth points, {len(cands)} outline candidates")
        if a.far:
            for i, c in enumerate(cands):
                print(f"  {i}: ({c['x']:.0f}, {c['y']:.0f}) angle {c['angle']:+.0f} {'long y' if c['long_y'] else 'long x'} score {c['score']:.0f}")
            stones = [Stone(c["x"], c["y"], c["angle"], c["long_y"], float("nan"), 0, float("nan"), c["score"]) for c in cands]
        else:
            stones = [examine(sc, c, s) for c in cands]
            for i, st in enumerate(stones):
                verdict = "PICKABLE" if st.ok else f"no: {st.reason}"
                print(f"  {i}: ({st.x:.0f}, {st.y:.0f}) angle {st.angle:+.1f} layer {st.layer:+d} top {st.top_z:.0f}  {verdict}")
            seen = [st for st in stones if not math.isnan(st.layer_z) and st.checks.get("cover", 0) >= 0.6 and st.score >= 40]
            if seen:
                anchor = seen[0]
                occ = occupancy(sc, grid_cells(anchor), s)
                print(f"grid from the anchor stone at ({anchor.x:.0f}, {anchor.y:.0f}) (i = along the long side, j = across); layer per cell:")
                for i in sorted({c["i"] for c in occ}):
                    row = [next(c for c in occ if c["i"] == i and c["j"] == j) for j in sorted({c["j"] for c in occ})]
                    print("  i=%+d  " % i + "  ".join("  ." if c["state"] == "unseen" else ("%+3d" % c["layer"] if c["state"] == "stone" else "  ~") for c in row))
                print("  (number = layer of the top surface there, 0 = reference layer; ~ = uneven; . = not seen)")
        if a.out:
            annotate(sc, stones, s["layer_top_z"], a.out)
            print(f"picture: {a.out}")
        return 0

    store = json.loads(a.positions.read_text()) if a.positions.exists() else {}
    if s["ref_pose"] not in store:
        raise SystemExit(f"taught pose '{s['ref_pose']}' missing in {a.positions}")
    r = store[s["ref_pose"]]
    ref = Pose(r["x"], r["y"], r["z"], tuple(r["q"]), tuple(r["conf"]))
    if a.real:
        from .robot import connect
        robot = connect()
        try:
            if not robot.state().ready_to_move:
                print("robot not ready (needs AUTO, motors on, program running)")
                return 1
            save = RUNS / "stack" / time.strftime("%Y%m%d-%H%M%S")
            pose, st = camera_pick(robot, s, store, a.near, a.allow_flip, lambda t: input(t).strip().lower() == "y", save_dir=save)
            print(f"scans and pictures: {save}")
        finally:
            robot.close()
    else:
        if not a.far or not a.close:
            ap.error("offline: give --far and --close scans, or use --real")
        far, close = load_scan(a.far, a.handeye), load_scan(a.close, a.handeye)
        st, _ = find_stone(far, lambda c: close, s, a.near, a.allow_flip)
        pose = pick_pose(st, ref, s) if st else None
    if pose is None:
        print("no pickable stone found")
        return 2
    print(f"pick pose (pressed): tool ({pose.x:.1f}, {pose.y:.1f}, {pose.z:.1f}), gripper turned {st.yaw:+.1f} deg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
