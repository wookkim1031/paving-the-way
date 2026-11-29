"""run4 pile picker: pick3's stone choice (every stone in the close view, closest to the robot first, height from
each stone's own top) with Grounding DINO instead of SAM for finding and landing on the stone.

Per wrist scan:
  1. Grounding DINO tiny boxes on the camera picture (about 0.5 s on the Mac GPU); no SAM
  2. per box, the depth points that fall into its central part; the stone's own top face = points within 20 mm of
     their 85th percentile height. Its height is the stone's top (no shared "top layer", so a false-high strip of
     depth next to the stone does not move it to another layer)
  3. landing: the top face's minimum rectangle gives the heading (any angle) and which side is long; Johan's 195 x 95
     edge template (stack.fit_outline) on a top view AT THAT HEIGHT refines centre and angle (+-4 deg, 0.25 deg steps)
  4. Johan's stack.check_grip at that height (outline, complete, flat, nothing higher beside it, camera room) and
     both suction cups on flat depth
  5. order: closest to the robot first (Johan, 29 Nov: never reach across the pile); plan2 takes the first one that
     also passes pile_model.qualify - like pick3, not only the first stone as run3 did

On the 29 Nov live close-ups pick3 (SAM) chose (-1061, -153) and (-1064, -152). Used by run4
(`--pile-model johan-dino`, the live default there).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import pile_model, stack

L, W = stack.L, stack.W
CUP_D, CUP_SPACING = 55.0, 135.0
CORE = 0.6                      # share of a DINO box (around its centre) whose depth counts as this stone


class Dino:
    """Grounding DINO only (pile_model.Detector without SAM)."""

    def __init__(self, device=None):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        name = "IDEA-Research/grounding-dino-tiny"
        self.proc = AutoProcessor.from_pretrained(name, local_files_only=True)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(name, local_files_only=True).to(self.device).eval()

    boxes = pile_model.Detector.boxes


def yaw_from_base_y(st) -> float:
    a = st.angle if st.long_y else st.angle + 90.0
    return (a + 90.0) % 180.0 - 90.0


def cups_ok(scan, st) -> bool:
    yaw = yaw_from_base_y(st)
    for off in (-CUP_SPACING / 2, CUP_SPACING / 2):
        c = np.array([st.x, st.y]) + stack.rz(yaw, (0, off))
        pts = scan.B[np.linalg.norm(scan.B[:, :2] - c, axis=1) <= CUP_D / 2]
        if len(pts) < 30 or np.percentile(np.abs(pts[:, 2] - st.top_z), 75) > 12:
            return False
    return True


def pixels(scan):
    """Image position of every depth point (base frame -> camera -> fisheye)."""
    pc = (scan.B - scan.tbc) @ scan.Rbc
    uv = cv2.fisheye.projectPoints(pc.reshape(-1, 1, 3).astype(np.float64), np.zeros(3), np.zeros(3), scan.K, scan.D)[0]
    return uv.reshape(-1, 2), pc[:, 2] > 0


def heading(xy):
    """(angle, long_y) in stack's convention from the top-face points' main axis, and the face's long/short sides
    (2-98 % extent, so slivers of a neighbour at the same height do not count)."""
    d = xy - xy.mean(0)
    vals, vecs = np.linalg.eigh(np.cov(d.T))
    v = vecs[:, 1]                                     # long axis
    u = np.array([-v[1], v[0]])
    long_mm = float(np.subtract(*np.percentile(d @ v, [98, 2])))
    short_mm = float(np.subtract(*np.percentile(d @ u, [98, 2])))
    # a box (long, short) turned by atan2(v) equals (short, long) turned by that - 90: second size = long side
    a = (math.degrees(math.atan2(v[1], v[0])) - 90.0 + 90.0) % 180.0 - 90.0
    if abs(a) <= 45:
        return a, True, long_mm, short_mm
    return (a - 90.0 if a > 0 else a + 90.0), False, long_mm, short_mm


def rough(scan, box, uv, front):
    """One DINO box -> the stone's own top (height, centre, heading) from depth, or None when no stone-like top."""
    x0, y0, x1, y1 = box
    cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * CORE / 2, (y1 - y0) * CORE / 2
    inside = front & (np.abs(uv[:, 0] - cx) <= hw) & (np.abs(uv[:, 1] - cy) <= hh)
    if inside.sum() < 80:
        return None
    z = scan.B[inside, 2]
    top = inside.copy()
    top[inside] = z > np.percentile(z, 85) - 20.0
    top_z = float(np.median(scan.B[top, 2]))
    # the top face: points in the whole box at that height (the box keeps same-height neighbours out)
    in_box = front & (uv[:, 0] >= x0) & (uv[:, 0] <= x1) & (uv[:, 1] >= y0) & (uv[:, 1] <= y1)
    near = in_box & (np.abs(scan.B[:, 2] - top_z) < 15.0)
    if near.sum() < 80:
        return None
    angle, long_y, long_mm, short_mm = heading(scan.B[near, :2])
    if not (40 <= short_mm <= 150 and 90 <= long_mm <= 280):
        return None                                    # not one stone's top (half seen, two stones, the floor)
    c = scan.B[near, :2].mean(0)
    return dict(x=float(c[0]), y=float(c[1]), top_z=top_z, angle=angle, long_y=long_y)


def land(scan, r, s):
    """Landing on one stone at its own height: Johan's 195 x 95 edge fit refines centre and angle, then his grip
    checks (no 180 deg wrist flip: pile_model.qualify in plan2 tests the taught side only, as pick3 does)."""
    f = stack.fit_outline(scan, (r["x"], r["y"]), r["top_z"], r["long_y"], search=40,
                          angles=np.arange(r["angle"] - 4, r["angle"] + 4.01, 0.25))
    st = stack.Stone(f["x"], f["y"], f["angle"], r["long_y"], r["top_z"], 0, r["top_z"], f["score"])
    st = stack.check_grip(scan, st, {**s, "layer_top_z": r["top_z"]})     # its own height is its layer
    if st.ok and not cups_ok(scan, st):
        st.ok, st.reason = False, "missing or uneven depth at a suction cup"
    st.checks["dino_score"] = r["score"]
    return st


def found(dino, scan):
    """Stones DINO finds in one scan with their own top from depth, one per stone, closest to the robot first."""
    uv, front = pixels(scan)
    h, w = scan.img.shape[:2]
    out = []
    for box, score in dino.boxes(scan.img, 0.2):
        if (box[2] - box[0]) * (box[3] - box[1]) > 0.08 * w * h:
            continue                                   # whole stack or several stones
        r = rough(scan, box, uv, front)
        if r is None:
            continue
        r["score"] = round(score, 2)
        if all(math.hypot(r["x"] - o["x"], r["y"] - o["y"]) > 60 for o in out):     # two boxes on one stone
            out.append(r)
    out.sort(key=lambda r: math.hypot(r["x"], r["y"]))
    return out


def stones(dino, scan, settings=None, first_ok=False):
    """Landed and checked stones, closest to the robot first; with first_ok, stop at the first that passes (pick3)."""
    s = dict(settings or stack.site())
    out = []
    for r in found(dino, scan):
        st = land(scan, r, s)
        if any(math.hypot(st.x - o.x, st.y - o.y) < 60 for o in out):
            continue
        out.append(st)
        if first_ok and st.ok:
            break
    return out


def pose_row(st) -> dict:
    yaw = yaw_from_base_y(st)
    corners = [[float(st.x + v[0]), float(st.y + v[1])]
               for v in (stack.rz(yaw, (k[0] * W / 2, k[1] * L / 2)) for k in ((-1, -1), (1, -1), (1, 1), (-1, 1)))]
    return dict(centre_xy_mm=[float(st.x), float(st.y)], top_z_mm=float(st.top_z), yaw_from_base_y_deg=float(yaw),
                size_mm=[L, W], outline_iou=float(st.score), depth_points=int(st.checks.get("depth_points", 0)),
                depth_spread_mm=st.checks.get("spread_mm"), outline_source="DINO box + own-height stack.fit_outline",
                dino_score=st.checks.get("dino_score"), checks=st.checks, poly_mm=corners)


class JohanDinoDetector:
    """Plan2 pile detector (propose / match), like pile_model.Detector and depth_first3.DepthFirstDetector."""

    def __init__(self, device=None):
        self.model = Dino(device)

    def propose(self, scan, plane_z):
        """Overview: where to look closer - every stone DINO finds, with its own top, closest to the robot first.
        No grip checks here (the close-up decides), so the overview costs one DINO pass."""
        return [dict(id=i, x=r["x"], y=r["y"], angle=r["angle"], long_y=r["long_y"], search_z=r["top_z"], plane_z=plane_z,
                     score=r["score"], block=dict(method="johan-dino"))
                for i, r in enumerate(found(self.model, scan))]

    def match(self, far, close, candidates):
        """Close-up: like pick3, every stone in view closest to the robot first; plan2 takes the first that passes
        pile_model.qualify. Stones refused by the checks here come back with their reason only."""
        landed = stones(self.model, close, first_ok=True)
        if not landed:
            return [{"id": candidates[0]["id"] if candidates else 0, "reason": "no stone found in the close view"}]
        rows = []
        for i, st in enumerate(landed):
            near = min(candidates, key=lambda c: math.hypot(st.x - c["x"], st.y - c["y"]), default=None)
            idx = near["id"] if near is not None and math.hypot(st.x - near["x"], st.y - near["y"]) < 80 else 1000 + i
            rows.append({"id": idx, "pose": pose_row(st)} if st.ok else
                        {"id": idx, "reason": f"({st.x:.0f}, {st.y:.0f}) top {st.top_z:.0f}: {st.reason}"})
        return rows
