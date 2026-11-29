"""Wrist pile modeling from a wide detection and independent close RGB-D evidence."""
import math

import cv2
import numpy as np

from . import stack
from .config import DATA
from .stack import L, W

PROMPT = "concrete paving brick. rectangular concrete block."


def top_view(s, z, x0, x1, y0, y1, mm):
    """Image of the plane at height z seen straight down; row = y, column = x (base frame)."""
    xs, ys = np.arange(x0, x1, mm), np.arange(y0, y1, mm)
    X, Y = np.meshgrid(xs, ys)
    pc = (np.stack([X, Y, np.full_like(X, z)], -1).reshape(-1, 3) - s["tbc"]) @ s["Rbc"]
    uv = cv2.fisheye.projectPoints(pc.reshape(-1, 1, 3).astype(np.float64), np.zeros(3), np.zeros(3), s["K"], s["D"])[0]
    uv = uv.reshape(len(ys), len(xs), 2).astype(np.float32)
    h, w = s["img"].shape[:2]
    bad = (pc[:, 2] <= 0).reshape(len(ys), len(xs)) | (uv[..., 0] < 0) | (uv[..., 1] < 0) | (uv[..., 0] >= w) | (uv[..., 1] >= h)
    uv[bad] = -1
    img = cv2.remap(s["img"], uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    return dict(img=img, x0=x0, y0=y0, mm=mm, valid=~bad)


def view_bounds(s, margin=50.0, max_side=1400.0):
    """Area of the scan that the camera sees on the ground, clipped around the point below the camera."""
    B = s["B"]
    x0, x1 = np.percentile(B[:, 0], [2, 98])
    y0, y1 = np.percentile(B[:, 1], [2, 98])
    cx, cy = s["tbc"][0], s["tbc"][1]
    half = max_side / 2
    return (max(x0 - margin, cx - half), min(x1 + margin, cx + half), max(y0 - margin, cy - half), min(y1 + margin, cy + half))


class Detector:
    """Grounding DINO boxes -> SAM 2 masks -> rotated rectangles."""

    def __init__(self, device=None):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        from ultralytics import SAM

        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        name = "IDEA-Research/grounding-dino-tiny"
        self.proc = AutoProcessor.from_pretrained(name, local_files_only=True)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(name, local_files_only=True).to(self.device).eval()
        weights = DATA / "vlad-blocks-dataset/weights/sam2.1_b.pt"
        if not weights.is_file():
            raise FileNotFoundError(f"missing SAM weights: {weights}")
        self.sam = SAM(str(weights))

    def propose(self, scan, plane_z):
        return overview(self, scan, plane_z)

    def match(self, far, close, candidates):
        rows = []
        for c in candidates:
            try:
                pose = close_match(self, vars(far), vars(close), c['block'], c['plane_z'])
                rows.append({'id': c['id'], 'pose': pose})
            except ValueError as exc:
                rows.append({'id': c['id'], 'reason': str(exc)})
        return rows

    def boxes(self, img, threshold=0.2):
        from PIL import Image

        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        inputs = self.proc(images=pil, text=PROMPT, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.dino(**inputs)
        res = self.proc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=threshold, text_threshold=0.2, target_sizes=[pil.size[::-1]])[0]
        return [(list(map(float, b)), float(sc)) for b, sc in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy())]

    def __call__(self, view):
        """Rotated block rectangles in base mm for a top view."""
        img, mm = view["img"], view["mm"]
        boxes = self.boxes(img)
        stone_px = (L * W) / (mm * mm)
        boxes = [(b, sc) for b, sc in boxes if (b[2] - b[0]) * (b[3] - b[1]) < 3.0 * stone_px / 0.5]   # no "whole stack" boxes
        if not boxes:
            return []
        res = self.sam.predict(img, bboxes=[b for b, _ in boxes], device=self.device, verbose=False)[0]
        masks = res.masks.data.cpu().numpy() if res.masks is not None else []
        rects = []
        for (box, score), m in zip(boxes, masks):
            if m.shape != img.shape[:2]:
                m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            r = mask_to_rect(m > 0.5, view, score)
            if r:
                rects.append(r)
        return dedupe(rects)


def mask_to_rect(mask, view, score):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    (cx, cy), (w, h), a = cv2.minAreaRect(c)
    if min(w, h) < 5:
        return None
    mm = view["mm"]
    long_px, short_px = max(w, h), min(w, h)
    # long-axis direction in pixels = in base x, y (row = y, column = x)
    th = math.radians(a if w >= h else a + 90)
    vx, vy = math.cos(th), math.sin(th)
    yaw = math.degrees(math.atan2(-vx, vy))           # 0 = long side along base +y (taught pick orientation)
    yaw = (yaw + 90) % 180 - 90
    poly = cv2.boxPoints(((cx, cy), (w, h), a))
    edge = (poly[:, 0].min() < 3 or poly[:, 1].min() < 3 or poly[:, 0].max() > mask.shape[1] - 4
            or poly[:, 1].max() > mask.shape[0] - 4)
    inside = view["valid"][np.clip(poly[:, 1].astype(int), 0, mask.shape[0] - 1),
                           np.clip(poly[:, 0].astype(int), 0, mask.shape[1] - 1)].all()
    return dict(
        centre=[view["x0"] + cx * mm, view["y0"] + cy * mm], yaw_deg=round(yaw, 2),
        length_mm=round(long_px * mm, 1), width_mm=round(short_px * mm, 1),
        fill=round(cv2.contourArea(c) / (w * h), 3), score=round(score, 3),
        complete=bool(not edge and inside),
        poly_mm=[[view["x0"] + p[0] * mm, view["y0"] + p[1] * mm] for p in poly],
    )


def dedupe(rects, dist=40.0):
    out = []
    for r in sorted(rects, key=lambda r: -r["score"]):
        if all(math.dist(r["centre"], o["centre"]) > dist for o in out):
            out.append(r)
    return out


def on_plane(camera, points, z):
    """Intersect camera-to-point rays with a horizontal plane, preserving indices."""
    d = points - camera
    scale = np.divide(z - camera[2], d[:, 2], out=np.full(len(d), np.nan),
                      where=np.abs(d[:, 2]) > 1e-6)
    scale[scale <= 0] = np.nan
    return camera[:2] + d[:, :2] * scale[:, None]


def in_quad(xy, corners):
    # Corners are the ordered vertices of a rotated rectangle.
    u, v = corners[1] - corners[0], corners[3] - corners[0]
    delta = xy - corners.mean(axis=0)
    return ((np.abs(delta @ u) < (u @ u) / 2) &
            (np.abs(delta @ v) < (v @ v) / 2))


def height_samples(scan, samples, corners, plane_z):
    rays = on_plane(scan["tbc"], samples, plane_z)
    core = corners.mean(axis=0) + 0.60 * (corners - corners.mean(axis=0))
    return samples[in_quad(rays, core)]


def surface(points):
    if len(points) < 30:
        raise ValueError("insufficient close depth")
    low, z, high = np.percentile(points[:, 2], [10, 50, 90])
    if high - low > 12:
        raise ValueError(f"mixed or uneven close depth ({high-low:.1f} mm spread)")
    return float(z), float(high - low)


def transfer_outline(far_view, near_view, pixel):
    """Match texture on this particular brick between two rectified colour images."""
    mask = np.zeros(far_view["valid"].shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(pixel).astype(np.int32), 255)
    sift = cv2.SIFT_create(contrastThreshold=0.012)
    def features(view, region):
        return sift.detectAndCompute(cv2.cvtColor(view["img"], cv2.COLOR_BGR2GRAY), region)
    ka, da = features(far_view, mask)
    kb, db = features(near_view, near_view["valid"].astype(np.uint8))
    if da is None or db is None or len(db) < 2:
        raise ValueError("insufficient shared texture")
    matches = cv2.BFMatcher().knnMatch(da, db, k=2)
    # SIFT may describe the same physical point at several orientations.
    src, dst, used = [], [], set()
    for a, b in sorted(matches, key=lambda pair: pair[0].distance):
        xy = tuple(round(v) for v in ka[a.queryIdx].pt)
        uv = tuple(round(v) for v in kb[a.trainIdx].pt)
        if a.distance < 0.78 * b.distance and xy not in src and uv not in used:
            src.append(xy)
            dst.append(uv)
            used.add(uv)
    if len(src) < 4:
        raise ValueError("insufficient distinct texture matches")
    src = np.float32(src)
    transform, inliers = cv2.estimateAffinePartial2D(src, np.float32(dst), ransacReprojThreshold=4)
    if transform is None:
        raise ValueError("no consistent texture motion")
    support = src[inliers.ravel().astype(bool)]
    if len(support) < 4 or len(support) < 0.6 * len(src):
        raise ValueError("ambiguous texture motion")
    if cv2.contourArea(cv2.convexHull(support)) < 0.045 * cv2.contourArea(pixel.astype(np.float32)):
        raise ValueError("texture matches confined to one small area")
    mapped = cv2.transform(pixel[None], transform)[0]
    scale = np.linalg.norm(transform[:, 0])
    yaw = math.degrees(math.atan2(transform[1, 0], transform[0, 0]))
    shift = np.linalg.norm(mapped.mean(axis=0) - pixel.mean(axis=0)) * near_view["mm"]
    if not 0.9 <= scale <= 1.1 or abs(yaw) > 10 or shift > 40:
        raise ValueError("texture motion inconsistent with wrist poses")
    return mapped, len(support), float(shift)


def depth_masks(close, view, z):
    """Connected top surfaces at the seed height, without clipping to the predicted outline."""
    mm = view["mm"]
    pts = close["B"]
    pts = pts[np.abs(pts[:, 2] - z) <= 12]
    pix = np.rint((pts[:, :2] - [view["x0"], view["y0"]]) / mm).astype(int)
    h, w = view["valid"].shape
    pix = pix[((pix >= 0) & (pix < [w, h])).all(axis=1)]
    mask = np.zeros((h, w), np.uint8)
    mask[pix[:, 1], pix[:, 0]] = 1
    # Bridge the sampling gaps in the depth grid on the 0.5 mm top view.
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] * mm**2 > 0.5 * L * W:
            yield np.uint8(labels == i)


def consistent_face(mask, view, expected, yaw):
    observed = mask_to_rect(mask, view, 1)
    if not observed or not observed["complete"] or observed["fill"] < 0.85:
        return None
    fitted = np.array(observed["poly_mm"], np.float32)
    area, _ = cv2.intersectConvexConvex(expected, fitted)
    union = cv2.contourArea(expected) + cv2.contourArea(fitted) - area
    overlap = area / union
    turn = abs((observed["yaw_deg"] - yaw + 90) % 180 - 90)
    if (overlap < 0.65 or turn > 10 or math.dist(observed["centre"], expected.mean(axis=0)) > 20
            or abs(observed["length_mm"] - L) > 22 or abs(observed["width_mm"] - W) > 15):
        return None
    return observed, overlap, turn


def close_match(detector, far, close, block, plane_z):
    if not block["complete"]:
        raise ValueError("incomplete overview outline")
    outline = np.array(block["poly_mm"], float)
    samples = close["B"]
    # Project CLOSE depth through the OVERVIEW outline. This gets a seed height
    # for this particular brick without rounding it to a stack layer.
    seed = height_samples(far, samples, outline, plane_z)
    if len(seed) < 30:
        raise ValueError("insufficient close depth under overview outline")
    z = float(np.median(seed[:, 2]))
    if np.mean(np.abs(seed[:, 2] - z) <= 12) < 0.60:
        raise ValueError("ambiguous initial top surface")
    predicted = on_plane(far["tbc"], np.column_stack([outline, np.full(4, plane_z)]), z)
    if not np.isfinite(predicted).all():
        raise ValueError("overview rays do not intersect measured surface")
    cx, cy = predicted.mean(axis=0)
    bounds = (cx-155, cx+155, cy-155, cy+155, 0.5)
    view = top_view(close, z, *bounds)
    origin = np.array([view["x0"], view["y0"]])
    mm = view["mm"]
    mapped, matches, shift = transfer_outline(top_view(far, z, *bounds), view, (predicted-origin)/mm)
    expected = np.float32(origin + mapped * mm)
    faces = []
    method = "connected close depth"
    for mask in depth_masks(close, view, z):
        found = consistent_face(mask, view, expected, block["yaw_deg"])
        if found:
            faces.append(found)
    if not faces:
        # Touching bricks can share a height. Use the transferred outline as a
        # SAM prompt in that case and apply exactly the same identity checks.
        method = "close SAM mask"
        box = [*mapped.min(axis=0), *mapped.max(axis=0)]
        result = detector.sam.predict(view["img"], bboxes=[box], device=detector.device, verbose=False)[0]
        if result.masks is not None:
            h, w = view["valid"].shape
            for raw in result.masks.data.cpu().numpy():
                mask = cv2.resize(raw.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                found = consistent_face(mask, view, expected, block["yaw_deg"])
                if found:
                    faces.append(found)
    if len(faces) != 1:
        raise ValueError("no unique close outline consistent with the tracked brick")
    observed, overlap, turn = faces[0]
    corners = np.array(observed["poly_mm"], float)
    # Re-measure with ALL raw close points in the interior, including outliers.
    pts = height_samples(close, samples, corners, z)
    top_z, spread = surface(pts)
    if abs(top_z - z) > 12:
        raise ValueError("identified surface disagrees with seed height")
    rel = pts[:, :2] - observed["centre"]
    across, along = (rel @ stack.rz(observed["yaw_deg"], np.eye(2))).T
    if min(np.bincount((across > 0).astype(int) + 2 * (along > 0), minlength=4)) < 5:
        raise ValueError("incomplete top depth coverage")
    # Depth components already live in base XY. Only colour fits need to be
    # projected again when the refined height differs from the rendering plane.
    if method == "close SAM mask":
        corners = on_plane(close["tbc"], np.column_stack([corners, np.full(4, z)]), top_z)
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    return dict(centre_xy_mm=corners.mean(axis=0).tolist(), top_z_mm=top_z,
                yaw_from_base_y_deg=observed["yaw_deg"], size_mm=[float(max(sides)), float(min(sides))],
                depth_points=len(pts), depth_spread_mm=spread, outline_iou=overlap, outline_source=method,
                texture_inliers=matches, texture_shift_mm=shift, heading_difference_deg=turn,
                poly_mm=corners.tolist())



def overview(detector, scan, plane_z):
    raw = vars(scan)
    view = top_view(raw, plane_z, *view_bounds(raw), 1.0)
    candidates = []
    for index, block in enumerate(detector(view)):
        if not block["complete"] or block["fill"] < 0.85:
            continue
        # Known size seeds only the observation move; the close depth measures the top.
        scale = (block["length_mm"] + block["width_mm"]) / (L + W)
        if abs(block["width_mm"] / scale - W) > 15:
            continue
        z = scan.tbc[2] - (scan.tbc[2] - plane_z) / scale
        if not np.isfinite(z) or z >= scan.tbc[2]:
            continue
        centre = scan.tbc[:2] + (np.array(block["centre"]) - scan.tbc[:2]) / scale
        candidates.append(dict(id=index, x=centre[0], y=centre[1], angle=block["yaw_deg"], long_y=True,
                               search_z=float(z), plane_z=plane_z, block=block, score=block["score"]))
    return sorted(candidates, key=lambda c: (-c["search_z"], -c["score"]))


def qualify(scan, pose, settings):
    """Keep measured localization even when the physical gripper cannot use it."""
    x, y = pose["centre_xy_mm"]
    yaw, z = pose["yaw_from_base_y_deg"], pose["top_z_mm"]
    layer = round((z - settings["layer_top_z"]) / settings["layer_pitch"])
    stone = stack.Stone(x, y, yaw, True, z, layer, z, pose["outline_iou"])
    # Measured gripper dimensions from Vlad's cup fit. Both circular lips must
    # fit the measured rectangle and both contact areas need flat depth support.
    diameter = settings.get("cup_diameter_mm", 55.)
    spacing = settings.get("cup_spacing_mm", 135.)
    length, width = pose["size_mm"]
    if min(diameter, spacing) <= 0 or length < spacing + diameter or width < diameter:
        stone.reason = "both suction cups do not fit the measured face"
        return stone
    for offset in (-spacing / 2, spacing / 2):
        centre = [x, y] + stack.rz(yaw, (0, offset))
        points = scan.B[np.linalg.norm(scan.B[:, :2] - centre, axis=1) <= diameter / 2]
        # 75th percentile: the wrist depth has ~10% stray points at stone joints (29 Nov live pile), which the
        # 90th percentile turned into a refusal of flat stones
        if len(points) < 30 or np.percentile(np.abs(points[:, 2] - z), 75) > 12:
            stone.reason = "missing or uneven depth at a suction cup"
            return stone
    # Outline identity, physical size and IoU have already passed close_match.
    return stack.check_grip(scan, stone, settings, min_score=0.)
