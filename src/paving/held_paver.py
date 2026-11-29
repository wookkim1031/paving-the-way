"""Measure the top face of a held paver and transform the flange target with it."""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .plan2 import footprint_covered, stone_axes
from .robot import Pose


@dataclass
class HeldFace:
    center: np.ndarray
    axes: np.ndarray
    size_mm: np.ndarray
    plane_spread_mm: float


def outline_in_view(top, axes, size, camera, camera_axes, lens):
    """Reject a clipped nominal outline using the colour field of view as an upper bound."""
    corners = np.array([[x, y, 0.] for x in (-size[0] / 2, size[0] / 2)
                        for y in (-size[1] / 2, size[1] / 2)])
    optical = (corners @ axes.T + top - camera) @ camera_axes
    if np.any(optical[:, 2] <= 0):
        return False
    if 'image_size' not in lens:
        return True
    pixels = cv2.fisheye.projectPoints(optical.reshape(1, -1, 3), np.zeros(3), np.zeros(3),
                                      np.asarray(lens['K'], dtype=float),
                                      np.asarray(lens['D'], dtype=float).reshape(4, 1))[0]
    return bool(np.all(pixels >= 0) and np.all(pixels < np.asarray(lens['image_size'])))


def measure(points, expected_top, axes, size):
    """Fit the top in 3D and require depth coverage across the fitted rectangle."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('invalid held depth point cloud')
    local = (points[np.isfinite(points).all(axis=1)] - expected_top) @ axes
    near = np.all(np.abs(local[:, :2]) <= size / 2 + 40, axis=1) & (np.abs(local[:, 2]) <= 32)
    face = local[near]
    core = np.all(np.abs(face[:, :2]) <= size * .32, axis=1)
    if np.count_nonzero(core) < 60:
        raise ValueError('too few depth samples on the expected held top face')
    design = np.column_stack((face[:, :2], np.ones(len(face))))
    height = face[:, 2]
    central = core & (np.abs(height - np.median(height[core])) <= 12)
    plane = np.linalg.lstsq(design[central], height[central], rcond=None)[0]
    for _ in range(2):
        in_plane = np.abs(height - design @ plane) <= 2
        if np.count_nonzero(in_plane & core) < max(60, .8 * np.count_nonzero(core)):
            raise ValueError('depth does not support a single held top plane')
        plane, _, rank, _ = np.linalg.lstsq(design[in_plane], height[in_plane], rcond=None)
        if rank < 3:
            raise ValueError('held top plane is underconstrained')
    residual = np.abs(height - design @ plane)
    top = face[residual <= 2]
    spread = float(np.percentile(residual[core], 90))
    if spread > 1.5:
        raise ValueError('held top depth is too noisy to check tilt')

    normal = np.array([-plane[0], -plane[1], 1.])
    normal /= np.linalg.norm(normal)
    u = np.array([1., 0., 0.]) - normal[0] * normal
    u /= np.linalg.norm(u)
    basis = np.column_stack((u, np.cross(normal, u)))
    uv = top @ basis
    center, (length, width), angle = cv2.minAreaRect(uv.astype(np.float32))
    if length < width:
        length, width, angle = width, length, angle + 90
    measured = np.array([length, width])
    if np.any(np.abs(measured - size) > 3):
        raise ValueError('held top outline is clipped or does not match the paver dimensions')
    if not footprint_covered((uv - center) @ stone_axes(angle), measured):
        raise ValueError('held top depth has gaps across the paver outline')
    symmetry = 90 if abs(size[0] - size[1]) <= 5 else 180
    angle = (angle + symmetry / 2) % symmetry - symmetry / 2
    height_on_normal = plane[2] * normal[2]
    center_3d = basis @ center + normal * height_on_normal
    measured_axes = np.column_stack((basis @ stone_axes(angle), normal))
    return HeldFace(expected_top + axes @ center_3d, axes @ measured_axes, measured, spread)


def alignment(face, expected_top, axes, size, height):
    """Measure how far any top or bottom corner moves from the planned vertical sweep."""
    corners = np.array([[x, y, z] for x in (-size[0] / 2, size[0] / 2)
                        for y in (-size[1] / 2, size[1] / 2) for z in (0., -height)])
    delta = (corners @ (face.axes - axes).T + face.center - expected_top) @ axes
    normal = axes.T @ face.axes[:, 2]
    return {
        'offset_mm': ((face.center - expected_top) @ axes).tolist(),
        'size_mm': face.size_mm.tolist(),
        'tilt_deg': math.degrees(math.atan2(math.hypot(*normal[:2]), normal[2])),
        'roll_deg': math.degrees(math.atan2(-normal[1], normal[2])),
        'pitch_deg': math.degrees(math.atan2(normal[0], normal[2])),
        'xy_corner_error_mm': float(np.max(np.linalg.norm(delta[:, :2], axis=1))),
        'height_error_mm': float(np.max(np.abs(delta[:, 2]))),
        'plane_spread_mm': face.plane_spread_mm,
    }


def corrected_seat(face, tool, seat_top, axes):
    """Map the observed top pose onto the bed, including the flange-to-paver lever arm."""
    rotation = axes @ face.axes.T
    relative = face.center - [tool.x, tool.y, tool.z]
    xyz = seat_top - rotation @ relative
    rotvec = cv2.Rodrigues(rotation)[0].ravel()
    angle = float(np.linalg.norm(rotvec))
    correction_xyz = rotvec * (.5 if angle < 1e-8 else math.sin(angle / 2) / angle)
    correction_w = math.cos(angle / 2)
    w, *q = tool.q
    quaternion = np.r_[correction_w * w - correction_xyz @ q,
                       correction_w * np.asarray(q) + w * correction_xyz + np.cross(correction_xyz, q)]
    quaternion /= np.linalg.norm(quaternion)
    return Pose(*map(float, xyz), tuple(map(float, quaternion)), tool.conf)
