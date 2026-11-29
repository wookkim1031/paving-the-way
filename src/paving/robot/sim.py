"""Simulated GoFa for offline work (28 Nov): same interface as ABBRobot, real kinematics, scene with blocks.

The simulator checks the PavingServer workspace box, joint limits (with a 6 deg margin), and the
Cartesian path for MoveL (solved step by step to detect a wrist flip or joint limit). It uses the
requested TCP speed to estimate travel time.

State lives in a JSON file (default data/sim/state.json), so several processes see the same robot: a script
moving it, the ROS bridge publishing /joint_states for RViz, and the scene node drawing the blocks.

Blocks: when the suction switches on and a block top lies under the gripper (within 25 mm in x/y and 8 mm
in height) it is picked up and moves with the tool; when the suction switches off it lands on whatever is
below it (another block or the ground). Block top height = tool z at first touch (same convention as our
real recipe: on the stack layer first touch was tool z -107, pressed -124).

    from paving.robot import connect
    r = connect(sim=True)            # or ROBOT_SIM=1 in the environment / .env
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

from ..config import DATA
from .base import Pose, RobotError, RobotState, normalize_move_speed
from .kinematics import GofaKinematics, _rot

STATE = Path(os.environ.get("PAVING_SIM_STATE", DATA / "sim" / "state.json"))
BOX = {"x": (-1100.0, 850.0), "y": (-900.0, 400.0), "z": (-300.0, 900.0)}      # live PavingServer box, 28 Nov
START_JOINTS = [-95.4, 4.5, 59.2, -179.5, 59.5, -88.3]                           # stack_view_high
BLOCK = (195.0, 95.0, 78.0)
GROUND_Z = -355.0          # sand: bed seat tool z -277 minus one block height (28 Nov measurement)
PICK_XY_TOL, PICK_Z_TOL = 25.0, 8.0


def _default_blocks():
    """Stack top layer as found on 28 Nov: a row of blocks with 198 mm pitch at tool z -107 (first touch)."""
    blocks = []
    for k, y in enumerate((-335.0, -533.0, -137.0)):
        blocks.append({"id": f"stack{k}", "x": -741.7, "y": y, "top": -107.0, "yaw": 90.0, "held": False})
    return blocks


def _rotvec(R):
    w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s, c = np.linalg.norm(w), (np.trace(R) - 1) / 2
    return w if s < 1e-12 else w / s * math.atan2(s, c)


def _quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return (w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w))
    x = math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    return ((R[2, 1] - R[1, 2]) / (4 * x), x, (R[0, 1] + R[1, 0]) / (4 * x), (R[0, 2] + R[2, 0]) / (4 * x))


def _R(q):
    w, x, y, z = np.array(q) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class _SimRws:
    """Just enough of RWSClient for the scripts that read DO1 or the event log."""

    def __init__(self, sim: "SimRobot"):
        self.sim = sim

    @staticmethod
    def first_state(d):
        items = d.get("state") or d.get("_embedded", {}).get("resources") or [{}]
        return items[0]

    def get(self, path):
        if "ABB_Scalable_IO_0_DO1" in path:
            return {"state": [{"lvalue": "0" if self.sim._load()["vacuum"] else "1", "lstate": "simulated"}]}
        if path.startswith("/rw/elog"):
            return {"_embedded": {"resources": []}}
        if path.startswith("/ctrl/clock"):
            return {"state": [{"datetime": time.strftime("%Y-%m-%d T %H:%M:%S")}]}
        return {"state": [{}]}


class SimRobot:
    def __init__(self, time_scale: float = 1.0, verbose: bool = True, reset: bool = False, state_file: Path = STATE):
        self.kin = GofaKinematics()
        self.time_scale = time_scale
        self.verbose = verbose
        self.state_file = Path(state_file)
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.rws = _SimRws(self)
        if reset or not self.state_file.exists():
            self._save({"joints": START_JOINTS, "vacuum": False, "blocks": _default_blocks(), "status": "ready",
                        "cmd_id": 0, "log": []})

    # ---- state file
    def _load(self) -> dict:
        for _ in range(5):
            try:
                return json.loads(self.state_file.read_text())
            except (json.JSONDecodeError, FileNotFoundError):
                time.sleep(0.02)
        raise RobotError("simulator state file unreadable")

    def _save(self, s: dict) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(s))
        tmp.replace(self.state_file)

    def _say(self, text: str) -> None:
        if self.verbose:
            print(f"[sim robot] {text}")

    # ---- kinematics
    def fk(self, joints_deg):
        T = np.eye(4)
        it = iter(joints_deg)
        for fixed, axis in self.kin.links:
            T = T @ fixed
            if axis is not None:
                A = np.eye(4)
                A[:3, :3] = _rot(axis, math.radians(next(it)))
                T = T @ A
        return T[:3, :3], T[:3, 3] * 1000.0

    def ik(self, R_goal, t_goal, seed_deg, iters=60):
        q = np.radians(np.array(seed_deg, float))
        for _ in range(iters):
            R, t = self.fk(np.degrees(q))
            e = np.r_[(np.asarray(t_goal) - t) / 1000.0, _rotvec(R_goal @ R.T)]
            if np.linalg.norm(e[:3]) < 5e-5 and np.linalg.norm(e[3:]) < 5e-5:
                return np.degrees(q)
            J = np.zeros((6, 6))
            for k in range(6):
                dq = np.zeros(6)
                dq[k] = 1e-6
                R2, t2 = self.fk(np.degrees(q + dq))
                J[:3, k] = (t2 - t) / 1000.0 / 1e-6
                J[3:, k] = _rotvec(R2 @ R.T) / 1e-6
            q += J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e)
        return None

    def _check_joints(self, q, margin=1.0):
        for k, (v, (lo, hi)) in enumerate(zip(q, self.kin.limits_deg)):
            if not lo + margin <= v <= hi - margin:
                raise RobotError(f"joint {k + 1} would reach {v:.1f} deg (limit {lo:.0f}..{hi:.0f})")

    @staticmethod
    def _check_box(t):
        for i, ax in enumerate("xyz"):
            lo, hi = BOX[ax]
            if not lo <= t[i] <= hi:
                raise RobotError(f"target outside workspace limits ({ax} = {t[i]:.0f})")

    # ---- interface of ABBRobot
    def state(self) -> RobotState:
        return RobotState(ctrl_state="motoron", op_mode="AUTO", rapid_running=True, extra={"sim": True})

    def joints(self) -> list:
        return list(self._load()["joints"])

    def pose(self) -> Pose:
        R, t = self.fk(self.joints())
        return Pose(float(t[0]), float(t[1]), float(t[2]), tuple(float(v) for v in _quat(R)), (0, 0, 0, 0))

    def read(self, name: str) -> str:
        s = self._load()
        return {"status_msg": f'"{s.get("status", "ready")}"', "status": "0", "cmd_id": str(s.get("cmd_id", 0)),
                "done_id": str(s.get("cmd_id", 0)), "spd": "[50,30,5000,1000]"}.get(name, "0")

    def move(self, target: Pose, speed: float = 50.0, linear: bool = True, timeout: float = 60.0) -> None:
        speed = normalize_move_speed(speed)
        t1 = np.array([target.x, target.y, target.z])
        self._check_box(t1)
        q0 = np.array(self.joints())
        R0, t0 = self.fk(q0)
        R1 = _R(target.q)
        dist = float(np.linalg.norm(t1 - t0))
        ang = math.degrees(np.linalg.norm(_rotvec(R1 @ R0.T)))
        n = max(2, int(max(dist / 5.0, ang / 1.0)))                  # 5 mm / 1 deg steps
        path, q = [], q0
        for k in range(1, n + 1):
            s = k / n
            t = t0 + (t1 - t0) * s
            Rk = _R_slerp(R0, R1, s)
            qk = self.ik(Rk, t, q)
            if qk is None:
                raise RobotError(f"no joint solution on the straight line at {100 * s:.0f} % (singular or out of reach)")
            if np.max(np.abs(qk - q)) > 20:
                raise RobotError(f"wrist would flip on the way (joint jump {np.max(np.abs(qk - q)):.0f} deg)")
            self._check_joints(qk)
            path.append(qk)
            q = qk
        self._run(path, max(dist, ang * 3) / speed, f"{'MoveL' if linear else 'MoveJ'} to ({t1[0]:.0f}, {t1[1]:.0f}, "
                  f"{t1[2]:.0f}) at {speed:g} mm/s, {dist:.0f} mm")

    def move_joints(self, joints_deg: list, speed: float = 50.0, timeout: float = 90.0) -> None:
        speed = normalize_move_speed(speed)
        q1 = np.array(joints_deg, float)
        self._check_joints(q1)
        _, t1 = self.fk(q1)
        self._check_box(t1)
        q0 = np.array(self.joints())
        n = max(2, int(np.max(np.abs(q1 - q0)) / 1.0))
        path = [q0 + (q1 - q0) * k / n for k in range(1, n + 1)]
        tcp = sum(np.linalg.norm(self.fk(path[k])[1] - self.fk(path[k - 1] if k else q0)[1]) for k in range(len(path)))
        rot = float(np.max(np.abs(q1 - q0)))
        self._run(path, max(tcp / speed, rot / 60.0), f"MoveAbsJ to {np.round(q1, 1).tolist()} at {speed:g} mm/s")

    def turn_joint1(self, delta_deg: float, speed: float = 200.0) -> None:
        j = self.joints()
        self.move_joints([j[0] + delta_deg] + j[1:], speed=speed)

    def vacuum(self, on: bool) -> None:
        s = self._load()
        _, t = self.fk(s["joints"])
        if on and not s["vacuum"]:
            # touching = tool between 2 mm above first touch and 25 mm pressed past it
            cand = [b for b in s["blocks"] if not b["held"] and math.hypot(b["x"] - t[0], b["y"] - t[1]) < PICK_XY_TOL
                    and -2.0 <= b["top"] - t[2] <= 25.0]
            if cand:
                b = min(cand, key=lambda b: math.hypot(b["x"] - t[0], b["y"] - t[1]))
                b["held"] = True
                b["dx"], b["dy"], b["dz"] = b["x"] - t[0], b["y"] - t[1], 0.0     # hangs with its top at the lips
                self._say(f"suction on: picked {b['id']} (off-centre {math.hypot(b['dx'], b['dy']):.0f} mm)")
            else:
                self._say("suction on: nothing under the gripper")
        if not on and s["vacuum"]:
            for b in s["blocks"]:
                if b["held"]:
                    b["held"] = False
                    below = [o["top"] for o in s["blocks"] if o is not b and not o["held"]
                             and abs(o["x"] - b["x"]) < 120 and abs(o["y"] - b["y"]) < 120
                             and o["top"] <= b["top"] - BLOCK[2] + 5]
                    support = max(below) if below else GROUND_Z            # what the block's bottom lands on
                    fall = (b["top"] - BLOCK[2]) - support
                    b["top"] = b["top"] - max(0.0, fall)
                    self._say(f"suction off: {b['id']} released" + (f", FELL {fall:.0f} mm" if fall > 3 else ""))
        s["vacuum"] = bool(on)
        s["log"] = (s.get("log", []) + [{"t": time.time(), "vacuum": bool(on)}])[-200:]
        self._save(s)

    def _run(self, path, duration_s, text):
        self._say(text)
        s = self._load()
        held = [b for b in s["blocks"] if b["held"]]
        dt = duration_s * self.time_scale / max(1, len(path))
        for q in path:
            s["joints"] = [float(v) for v in q]
            _, t = self.fk(q)
            for b in held:
                b["x"], b["y"], b["top"] = t[0] + b["dx"], t[1] + b["dy"], t[2] + b["dz"]
            s["cmd_id"] = s.get("cmd_id", 0)
            self._save(s)
            if dt > 0:
                time.sleep(dt)
        s["cmd_id"] = s.get("cmd_id", 0) + 1
        s["status"] = "moved"
        s["log"] = (s.get("log", []) + [{"t": time.time(), "move": text}])[-200:]
        self._save(s)

    # ---- program handling: nothing to do in the simulator
    def set_limits(self, x, y, z):
        BOX.update({"x": tuple(x), "y": tuple(y), "z": tuple(z)})

    def stop_program(self): pass
    def start_program(self): pass
    def pp_to_routine(self, *a, **k): pass
    def pp_to_main(self): pass
    def module_loaded(self, *a, **k): return True
    def install_module(self, *a, **k): pass
    def close(self): pass


def _R_slerp(R0, R1, s):
    w = _rotvec(R1 @ R0.T)
    a = np.linalg.norm(w)
    return R0 if a < 1e-9 else _rot(w / a, a * s) @ R0
