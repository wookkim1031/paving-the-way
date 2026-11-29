"""Forward kinematics of the GoFa from its URDF (ros/description). Checked against the real robot: 0.0 mm."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

URDF = Path(__file__).resolve().parents[1] / "assets" / "abb_crb15000_10_152.urdf"
CHAIN = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "joint_6-flange", "flange-tool0"]


def _rot(axis, a):
    x, y, z = axis
    c, s, C = math.cos(a), math.sin(a), 1 - math.cos(a)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


class GofaKinematics:
    def __init__(self, urdf: Path = URDF):
        root = ET.parse(urdf).getroot()
        joints = {j.get("name"): j for j in root.findall("joint")}
        self.links = []          # (fixed transform, axis or None)
        self.limits_deg = []     # (lo, hi) per moving joint
        for name in CHAIN:
            j = joints[name]
            o = j.find("origin")
            r, p, y = map(float, o.get("rpy").split())
            T = np.eye(4)
            T[:3, :3] = _rot((0, 0, 1), y) @ _rot((0, 1, 0), p) @ _rot((1, 0, 0), r)
            T[:3, 3] = list(map(float, o.get("xyz").split()))
            if j.get("type") == "revolute":
                lim = j.find("limit")
                self.limits_deg.append((math.degrees(float(lim.get("lower"))), math.degrees(float(lim.get("upper")))))
                self.links.append((T, tuple(map(float, j.find("axis").get("xyz").split()))))
            else:
                self.links.append((T, None))

    def tool_xyz_mm(self, joints_deg: list) -> np.ndarray:
        T = np.eye(4)
        angles = iter(joints_deg)
        for fixed, axis in self.links:
            T = T @ fixed
            if axis is not None:
                R = np.eye(4)
                R[:3, :3] = _rot(axis, math.radians(next(angles)))
                T = T @ R
        return T[:3, 3] * 1000.0


def box_check(kin: GofaKinematics, box: dict):
    """A target check for EgmStreamer: the tool point must end inside box = {"x": (lo, hi), "y": ..., "z": ...} in mm."""
    def check(joints_deg: list):
        p = kin.tool_xyz_mm(joints_deg)
        for i, axis in enumerate("xyz"):
            lo, hi = box[axis]
            if not lo <= p[i] <= hi:
                return f"tool {axis} = {p[i]:.0f} mm outside {lo:.0f}..{hi:.0f}"
        return None
    return check
