"""Measure the new paver's top outline in matched pre- and post-placement views."""

from dataclasses import dataclass

import cv2
import numpy as np


PAD_MM = 24
SEARCH_MM = 14
MM_PER_PIXEL = 0.75


@dataclass
class Reference:
    scan: object
    center: np.ndarray
    axes: np.ndarray
    size: np.ndarray
    image: np.ndarray
    base_points: np.ndarray
    expected: np.ndarray
    region: tuple
    fixed: np.ndarray
    features: np.ndarray

    def bed_xy(self, pixels):
        uv = np.asarray(pixels) * MM_PER_PIXEL - self.size / 2 - PAD_MM
        return uv @ self.axes.T + self.center


def repeats_view(before, after):
    """The robot pose rectifies the images; a local alignment removes small residual drift."""
    scale = np.linalg.norm(before.q) * np.linalg.norm(after.q)
    if not scale:
        return False
    cosine = abs(float(np.dot(before.q, after.q))) / scale
    return bool(np.linalg.norm(before.tool - after.tool) <= 8 and cosine >= np.cos(np.deg2rad(1.5)))


def rectify(scan, base_points):
    if scan.img is None:
        raise ValueError('inspection image is missing')
    pc = (base_points - scan.tbc) @ scan.Rbc
    h, w = scan.img.shape[:2]
    if np.any(pc[..., 2] <= 0):
        raise ValueError('inspection patch is behind the camera')
    uv = cv2.fisheye.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), scan.K, scan.D)[0]
    uv = uv.reshape(*base_points.shape[:2], 2).astype(np.float32)
    if not np.isfinite(uv).all() or np.any(uv < 1) or np.any(uv >= [w - 1, h - 1]):
        raise ValueError('inspection view does not cover the full slot and surrounding edges')
    # Reject a distant view even if the whole patch falls inside the image.
    projected = np.array([uv[0, 0], uv[0, -1], uv[-1, -1], uv[-1, 0]])
    edges = np.linalg.norm(np.roll(projected, -1, axis=0) - projected, axis=1)
    world_edges = MM_PER_PIXEL * np.array([uv.shape[1] - 1, uv.shape[0] - 1] * 2)
    if np.any(edges / world_edges < 0.8):
        raise ValueError('inspection view has insufficient image resolution')
    gray = cv2.cvtColor(scan.img, cv2.COLOR_BGR2GRAY)
    return cv2.remap(gray, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)


def prepare(scan, frame, stone, height):
    center = np.array([stone['x_mm'], stone['y_mm']])
    size = np.array([stone['length_mm'], stone['width_mm']])
    angle = np.deg2rad(stone['angle_deg'])
    c, s = np.cos(angle), np.sin(angle)
    axes = np.array([[c, -s], [s, c]])
    u, v = np.meshgrid(*(np.arange(0, d + 2 * PAD_MM, MM_PER_PIXEL) - d / 2 - PAD_MM for d in size))
    xy = np.stack((u, v), axis=-1) @ axes.T + center
    local = np.dstack((xy, np.full(u.shape, height)))
    points = local @ frame.axes.T + frame.origin
    expected = (np.array([[0, 0], [size[0], 0], size, [0, size[1]]]) + PAD_MM) / MM_PER_PIXEL
    image = rectify(scan, points)
    lo = np.floor(expected.min(axis=0) - SEARCH_MM / MM_PER_PIXEL).astype(int)
    hi = np.ceil(expected.max(axis=0) + SEARCH_MM / MM_PER_PIXEL).astype(int)
    region = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
    fixed = np.full(image.shape, 255, np.uint8)
    fixed[region] = 0
    features = cv2.goodFeaturesToTrack(image, 100, .01, 4, mask=fixed)
    if features is None or len(features) < 5 or np.linalg.norm(np.ptp(features[:, 0], axis=0)) < 30 / MM_PER_PIXEL:
        raise ValueError('inspection view needs visible reference features around the slot')
    return Reference(scan, center, axes, size, image, points, expected, region, fixed != 0, features)


def register(before, after, corners):
    """Estimate residual translation using features outside the new footprint's search region."""
    translation = stationary_translation(before, after, corners, max_mm=3)
    if translation is None:
        return None
    matrix = np.column_stack((np.eye(2), -translation))
    return cv2.warpAffine(after, matrix, before.shape[::-1], borderMode=cv2.BORDER_REFLECT101)


def stationary_translation(before, after, corners, max_mm):
    flow_options = dict(winSize=(11, 11), maxLevel=1)
    moved, forward, _ = cv2.calcOpticalFlowPyrLK(before, after, corners, None, **flow_options)
    returned, backward, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None, **flow_options)
    drift = (moved - corners).reshape(-1, 2)
    good = (forward.ravel() == 1) & (backward.ravel() == 1)
    good &= np.linalg.norm((returned - corners).reshape(-1, 2), axis=1) < .65
    good &= np.linalg.norm(drift, axis=1) <= max_mm / MM_PER_PIXEL
    if np.count_nonzero(good) < 5:
        return None
    translation = np.median(drift[good], axis=0)
    consistent = good & (np.linalg.norm(drift - translation, axis=1) < .9)
    if np.count_nonzero(consistent) < max(5, np.count_nonzero(good) * .65):
        return None
    if np.linalg.norm(np.ptp(corners.reshape(-1, 2)[consistent], axis=0)) < 30 / MM_PER_PIXEL:
        return None
    return np.median(drift[consistent], axis=0)


def stationary_offset_mm(reference, scan):
    captured = rectify(scan, reference.base_points)
    translation = stationary_translation(reference.image, captured, reference.features, max_mm=7)
    return None if translation is None else float(np.linalg.norm(translation) * MM_PER_PIXEL)


def compare(reference, scan, position_mm=2.0, yaw_deg=1.0):
    result = {'status': 'inconclusive', 'expected_corners_bed_mm': reference.bed_xy(reference.expected).tolist(),
              'position_tolerance_mm': position_mm, 'yaw_tolerance_deg': yaw_deg}
    if not repeats_view(reference.scan, scan):
        return {**result, 'reason': 'post-placement viewpoint differs from the reference'}, None
    try:
        captured = rectify(scan, reference.base_points)
    except ValueError as exc:
        return {**result, 'reason': str(exc)}, None
    before = reference.image
    aligned = register(before, captured, reference.features)
    if aligned is None:
        return {**result, 'reason': 'could not align stationary features surrounding the slot'}, None

    delta = aligned.astype(np.int16) - before
    outside = delta[reference.fixed]
    residual = np.abs(delta - np.median(outside))
    threshold = max(24, float(np.percentile(residual[reference.fixed], 98)) + 7)
    mask = np.zeros(before.shape, np.uint8)
    region = reference.region
    mask[region] = (residual[region] > threshold).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    expected = np.rint(reference.expected).astype(np.int32)
    panels = [cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) for img in (before, aligned)]
    for panel in panels:
        cv2.polylines(panel, [expected], True, (0, 215, 255), 1, cv2.LINE_AA)
    if not contours:
        return {**result, 'reason': 'new stone outline is not visible'}, np.hstack(panels)
    contour = max(contours, key=cv2.contourArea)
    center, size, _ = rectangle = cv2.minAreaRect(contour)
    if (min(size) == 0 or np.any(np.abs(np.sort(size)[::-1] * MM_PER_PIXEL - reference.size) > 8)
            or cv2.contourArea(contour) < 0.88 * size[0] * size[1]):
        return {**result, 'reason': 'changed region does not resolve a complete paver outline'}, np.hstack(panels)

    observed = cv2.boxPoints(rectangle)
    edges = np.roll(observed, -1, axis=0) - observed
    long_edge = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    yaw = (np.rad2deg(np.arctan2(long_edge[1], long_edge[0])) + 90) % 180 - 90
    shift = reference.bed_xy(center) - reference.center
    result.update(observed_corners_bed_mm=reference.bed_xy(observed).round(2).tolist(),
                  offset_xy_mm=shift.round(2).tolist(), offset_yaw_deg=round(float(yaw), 2))
    measured = np.array([np.linalg.norm(shift), abs(yaw)])
    limits = np.array([position_mm, yaw_deg])
    guard = np.array([MM_PER_PIXEL, .25])
    if np.any(measured - guard > limits):
        result.update(status='out of tolerance', reason='outline position or angle exceeds tolerance')
    elif np.all(measured + guard <= limits):
        result.update(status='verified', reason='outline position and angle within tolerance')
    else:
        result['reason'] = 'outline is near the tolerance boundary'
    cv2.polylines(panels[1], [np.rint(observed).astype(np.int32)], True, (70, 255, 60), 1, cv2.LINE_AA)
    return result, np.hstack(panels)
