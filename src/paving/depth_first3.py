"""Frozen copy for run3 (29 Nov 2026 night, with that night's fixes) of pile_depth_first.py.

Depth-first pile analysis for plan2 / run2 (``--pile-model depth-first``).

Same interface as ``pile_model.Detector``: ``propose(scan, plane_z)`` on the pile overview, ``match(far, close,
candidates)`` on the close view, so the planner, the move over a candidate (``close=candidate``) and the grip checks
(``pile_model.qualify`` -> ``stack.check_grip``) stay unchanged.

propose - depth only, no model:
  "up" = normal of the largest plane in the depth points (floor and stone tops are parallel), so a turned or tilted
  camera does not matter. Heights along it on a 10 mm grid. Top level = the highest height that a stone-sized patch
  fills within a 20 mm band (a stone leaning on the pile spreads over 50+ mm and does not set it). Regions within half
  a stone (39 mm) of it, at least 0.6 stone in area, become candidates - nearest to the point under the camera first.
  The planner then puts the camera over the chosen region for the close view.

match - the model on the close view:
  Grounding DINO boxes -> SAM 2 masks (pile_model.Detector). Per mask a plane through the top-face depth points only
  (the highest points in the mask; side faces are lower), size in mm, tilt. Kept: on the top level from depth (not
  from how well stones segment), complete, 195 x 95 (+-25 / +-15 mm), not leaning against the others (<= 10 deg from
  their median normal), rectangular mask; among overlapping masks the most stone-like. Best = size, flatness and
  distance to the candidate region. Of the two wrist turns (cup row along the long side, 0 / 180 deg) it returns the one
  with the lower surface under the camera, so the camera housing sits over the free side.

Validated offline on the 28 Nov wrist pile shots. Not yet run on the robot.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import pile_model, stack

L, W, H = stack.L, stack.W, stack.H
HALF = H / 2
CELL = 10.0
MIN_CELL_POINTS = 3
# measured cup-row offset from the flange (Vlad, 28 Nov): only used to tell which side the camera ends up on;
# qualify() applies the planner's own settings afterwards
CUP_OFFSET = {"out_mm": 30.0, "along_mm": 0.0}


def camera_points(scan):
    """Depth points in the colour camera frame (mm) and their pixels."""
    P = (np.asarray(scan.B, float) - scan.tbc) @ scan.Rbc
    P = P[np.isfinite(P).all(1) & (P[:, 2] > 80)]
    uv, _ = cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), scan.K,
                                      np.asarray(scan.D, float).reshape(4, 1))
    uv = uv.reshape(-1, 2)
    h, w = scan.img.shape[:2]
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return P[ok], uv[ok]


def up_from_depth(P, iters=300, tol=6.0, seed=0):
    rng = np.random.default_rng(seed)
    sub = P[rng.choice(len(P), min(len(P), 6000), replace=False)]
    best, best_n = None, None
    for _ in range(iters):
        a, b, c = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((sub - a) @ n) < tol
        if best is None or inl.sum() > best.sum():
            best, best_n = inl, n
    Q = sub[best]
    n = np.linalg.svd(Q - Q.mean(0))[2][2]
    if n @ (-Q.mean(0)) < 0:
        n = -n
    return n / np.linalg.norm(n)


class HeightMap:
    def __init__(self, P, u, cell=CELL):
        self.u, self.cell = u, cell
        e1 = np.cross(u, [0.0, 1.0, 0.0])
        if np.linalg.norm(e1) < 1e-3:
            e1 = np.cross(u, [1.0, 0.0, 0.0])
        self.e1 = e1 / np.linalg.norm(e1)
        self.e2 = np.cross(u, self.e1)
        self.a, self.b, self.h = P @ self.e1, P @ self.e2, P @ u
        self.a0, self.b0 = self.a.min(), self.b.min()
        ia = ((self.a - self.a0) / cell).astype(int)
        ib = ((self.b - self.b0) / cell).astype(int)
        grid = np.full((ib.max() + 1, ia.max() + 1), np.nan)
        key = ib.astype(np.int64) * 100000 + ia
        order = np.argsort(key, kind="stable")
        k, hs = key[order], self.h[order]
        cut = np.flatnonzero(np.diff(k)) + 1
        for s, e in zip(np.r_[0, cut], np.r_[cut, len(k)]):
            if e - s >= MIN_CELL_POINTS:              # a cell hit by one or two stray depth points says nothing
                grid[k[s] // 100000, k[s] % 100000] = np.median(hs[s:e])
        self.grid = grid

    def to_cam(self, i, j, h):
        return (self.a0 + (i + 0.5) * self.cell) * self.e1 + (self.b0 + (j + 0.5) * self.cell) * self.e2 + h * self.u

    def top_level(self):
        g = self.grid
        min_cells = 0.6 * L * W / self.cell ** 2
        dil = cv2.dilate(np.where(np.isfinite(g), g, -1e9).astype(np.float32), np.ones((3, 3), np.uint8))
        gf = np.where(np.isfinite(g), g, np.where(dil > -1e8, dil, np.nan))
        vals = np.sort(gf[np.isfinite(gf)])[::-1]
        top = vals[-1]
        for v in vals[::5]:
            band = ((gf <= v + 5) & (gf > v - 20.0)).astype(np.uint8)
            # one connected stone-sized patch, not scattered noise cells that add up (29 Nov live close view:
            # flying pixels 65 mm above the real tops set the level and every real stone was refused)
            n, _, st, _ = cv2.connectedComponentsWithStats(band, 8)
            if n > 1 and st[1:, cv2.CC_STAT_AREA].max() >= min_cells:
                top = v
                break
        return float(top), gf


def regions(scan):
    """Top-level regions of stone size (stage 1), nearest to the point under the camera first."""
    P, _ = camera_points(scan)
    if len(P) < 200:
        return [], None
    u = up_from_depth(P)
    hm = HeightMap(P, u)
    top, gf = hm.top_level()
    plateau = (np.nan_to_num(gf, nan=-1e9) > top - HALF).astype(np.uint8)
    plateau = cv2.morphologyEx(plateau, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    plateau = cv2.morphologyEx(plateau, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(plateau, 8)
    i0, j0 = -hm.a0 / hm.cell, -hm.b0 / hm.cell
    out = []
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < 0.6 * L * W / hm.cell ** 2:
            continue
        hk = float(np.nanmedian(hm.grid[lab == k]))
        X = hm.to_cam(cen[k][0], cen[k][1], hk)
        Xb = scan.Rbc @ X + scan.tbc
        out.append(dict(x=float(Xb[0]), y=float(Xb[1]), z=float(Xb[2]), area_mm2=float(st[k, cv2.CC_STAT_AREA] * hm.cell ** 2),
                        dist=float(math.hypot(cen[k][0] - i0, cen[k][1] - j0) * hm.cell)))
    # Johan, 29 Nov: always the stone closest to the robot, never reach across the pile
    out.sort(key=lambda r: (math.hypot(r["x"], r["y"]), -r["z"]))
    return out, (scan.Rbc @ u).tolist()


def stone_planes(model, scan, P, uv, u):
    img = scan.img
    h, w = img.shape[:2]
    boxes = [(b, s) for b, s in model.boxes(img, 0.15) if (b[2] - b[0]) * (b[3] - b[1]) < 0.08 * w * h]
    if not boxes:
        return []
    res = model.sam.predict(img, bboxes=[b for b, _ in boxes], device=model.device, verbose=False)[0]
    masks = res.masks.data.cpu().numpy() if res.masks is not None else []
    K, D = scan.K, np.asarray(scan.D, float).reshape(4, 1)
    ui = np.clip(uv.astype(int), 0, [w - 1, h - 1])
    cand = []
    for m in masks:
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        m = m > 0.5
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        (cx, cy), (bw, bh), ang = cv2.minAreaRect(c)
        if min(bw, bh) < 8:
            continue
        box = cv2.boxPoints(((cx, cy), (bw, bh), ang))
        r = dict(mask=m, fill=cv2.contourArea(c) / (bw * bh),
                 edge=bool(box[:, 0].min() < 3 or box[:, 1].min() < 3 or box[:, 0].max() > w - 4 or box[:, 1].max() > h - 4))
        inner = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8))
        Q = P[inner[ui[:, 1], ui[:, 0]] > 0]
        if len(Q) >= 30:
            hq = Q @ u
            Q = Q[hq > np.percentile(hq, 85) - 20.0]          # top face only
        if len(Q) >= 30:
            keep = np.ones(len(Q), bool)
            for _ in range(3):
                coef = np.linalg.lstsq(np.c_[Q[keep, :2], np.ones(keep.sum())], Q[keep, 2], rcond=None)[0]
                res_ = Q[:, 2] - np.c_[Q[:, :2], np.ones(len(Q))] @ coef
                new = np.abs(res_) < max(6.0, np.percentile(np.abs(res_), 50))
                if new.sum() < 30:
                    break
                keep = new
            nrm = np.array([coef[0], coef[1], -1.0])
            nrm /= np.linalg.norm(nrm)
            if nrm @ u < 0:
                nrm = -nrm
            cen3 = np.median(Q[keep], 0)
            cen3[2] = coef[0] * cen3[0] + coef[1] * cen3[1] + coef[2]
            d = cen3 @ nrm
            rays = cv2.fisheye.undistortPoints(np.r_[box, [[cx, cy]]].reshape(-1, 1, 2).astype(float), K, D).reshape(-1, 2)
            rays = np.c_[rays, np.ones(len(rays))]
            pts = rays * (d / (rays @ nrm))[:, None]
            corners, centre = pts[:4], pts[4]
            e1, e2 = np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[1])
            ld = (corners[1] - corners[0]) / e1 if e1 >= e2 else (corners[2] - corners[1]) / e2
            r.update(n=nrm, centre=centre, long_dir=ld, length=max(e1, e2), width=min(e1, e2), height=float(centre @ u),
                     tilt_up=math.degrees(math.acos(min(1.0, float(nrm @ u)))), spread=float(np.percentile(np.abs(res_[keep]), 90)),
                     depth_points=int(keep.sum()))
        cand.append(r)

    def quality(r):
        if "n" not in r:
            return 1e3 + (1 - r["fill"])
        return abs(r["length"] - L) / 25 + abs(r["width"] - W) / 15 + (1 - r["fill"]) * 5
    stones = []
    for r in sorted(cand, key=quality):
        if any((r["mask"] & o["mask"]).sum() > 0.4 * min(r["mask"].sum(), o["mask"].sum()) for o in stones):
            continue
        stones.append(r)
    normals = [s["n"] for s in stones if "n" in s and s["fill"] >= 0.85]
    level = np.median(normals, 0) if normals else u
    level = level / np.linalg.norm(level)
    for s in stones:
        if "n" in s:
            s["lean"] = math.degrees(math.acos(min(1.0, float(s["n"] @ level))))
    return stones


class DepthFirstDetector:
    """Plan2 pile detector: stage 1 from depth only, stage 2 with the model over the chosen region."""

    def __init__(self, device=None):
        self.model = pile_model.Detector(device)

    def propose(self, scan, plane_z):
        regs, up = regions(scan)
        return [dict(id=i, x=r["x"], y=r["y"], angle=0.0, long_y=True, search_z=r["z"], plane_z=plane_z,
                     score=r["area_mm2"] / (L * W), block=dict(region=r, up_base=up, method="depth-first"))
                for i, r in enumerate(regs)]

    def match(self, far, close, candidates):
        P, uv = camera_points(close)
        if len(P) < 200:
            return [{"id": c["id"], "reason": "no depth in the close view"} for c in candidates]
        u = up_from_depth(P)
        top, _ = HeightMap(P, u).top_level()
        stones = stone_planes(self.model, close, P, uv, u)
        good = []
        for s in stones:
            if "n" not in s or s["edge"] or s["fill"] < 0.85:
                continue
            if abs(s["length"] - L) > 25 or abs(s["width"] - W) > 15 or s["lean"] > 10 or s["tilt_up"] > 20:
                continue
            if s["height"] < top - 3 * H:                     # floor or ground, not the pile
                continue
            good.append(s)
        rows = []
        emitted = set()
        cam_in_tool = getattr(close, "cam_in_tool", None)
        for c in candidates:
            if not good:
                rows.append({"id": c["id"], "reason": "no complete, flat 195 x 95 stone on the top level in the close view"})
                continue

            def base(s):
                return close.Rbc @ s["centre"] + close.tbc

            def score(s):
                d = float(np.hypot(*(base(s)[:2] - [c["x"], c["y"]])))
                # closest to the robot first (Johan, 29 Nov); a lower stone next to a higher one is left to
                # check_grip, which refuses it when the camera housing has no room
                return abs(s["length"] - L) / 25 + abs(s["width"] - W) / 15 + s["lean"] / 10 + d / 400 \
                    + float(np.hypot(*base(s)[:2])) / 50
            # every stone, closest to the robot first: the planner qualifies them in this order and takes the
            # first that passes (29 Nov: the closest was refused and run3 then had no pick)
            for s in sorted(good, key=score):
                if id(s) in emitted:
                    continue
                emitted.add(id(s))
                cb = base(s)
                lb = close.Rbc @ s["long_dir"]
                yaw = math.degrees(math.atan2(-lb[0], lb[1]))
                yaw = (yaw + 90) % 180 - 90
                rooms = {}
                if cam_in_tool is not None:
                    for y in (yaw, yaw + 180 if yaw < 0 else yaw - 180):
                        spot = stack.camera_xy(stack.tool_xy(cb[:2], y, CUP_OFFSET), y, cam_in_tool)
                        under = stack._box_mask(close.B[:, :2], spot, (80, 80), y)
                        rooms[y] = None if under.sum() < 15 else float(np.percentile(close.B[under, 2], 95))
                    known = {y: z for y, z in rooms.items() if z is not None}
                    if known:
                        yaw = min(known, key=known.get)                   # lower surface under the camera
                nb = close.Rbc @ s["n"]
                corners = []
                for k in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    v = stack.rz(yaw, (k[0] * W / 2, k[1] * L / 2))
                    corners.append([float(cb[0] + v[0]), float(cb[1] + v[1])])
                rows.append({"id": c["id"], "pose": dict(
                    centre_xy_mm=[float(cb[0]), float(cb[1])], top_z_mm=float(cb[2]), yaw_from_base_y_deg=float(yaw),
                    size_mm=[float(s["length"]), float(s["width"])], outline_iou=float(s["fill"]),
                    depth_points=s["depth_points"], depth_spread_mm=s["spread"], outline_source="depth-first SAM mask",
                    normal_base=[float(v) for v in nb], tilt_deg=float(s["tilt_up"]), lean_deg=float(s["lean"]),
                    camera_side_surface_z={f"{k:.0f}": v for k, v in rooms.items()}, poly_mm=corners)})
        return rows

