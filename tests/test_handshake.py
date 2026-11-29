"""Command handshake between ABBRobot._command and PavingServer, against a simulated controller.

The simulator follows rapid/PavingServer.mod: it latches each command when it starts, sets done_id to the id
it ran, and on a program start reports a pending command as aborted. Run: python3 -m pytest tests/test_handshake.py
"""
import threading
import time

from src.paving.robot.base import Pose, RobotError
from src.paving.robot.rws import ABBRobot

SYM = "/rw/rapid/symbol/RAPID/T_ROB1/PavingServer/"


class SimController:
    """RWS endpoints we use + the PavingMain loop in a thread. move_s: how long a move takes."""

    def __init__(self, move_s=0.2, reject=False, speedratio=100):
        self.v = {"cmd_id": 0, "cmd_type": 0, "done_id": 0, "status": 0, "status_msg": "ready", "cmd_speed": 50}
        self.move_s, self.reject, self.speedratio = move_s, reject, speedratio
        self.running, self.collide, self.stops = False, False, 0
        self.lock = threading.Lock()
        self.start()

    # ---- the RAPID program
    def start(self):
        with self.lock:
            if self.v["cmd_id"] != self.v["done_id"]:
                self.v["status"], self.v["status_msg"] = -2, "aborted: program restarted"
            else:
                self.v["status"], self.v["status_msg"] = 0, "ready"
            self.v["done_id"] = self.v["cmd_id"]
            self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            if self.v["cmd_id"] == self.v["done_id"]:
                time.sleep(0.005)
                continue
            my_id, my_type = self.v["cmd_id"], self.v["cmd_type"]
            self.v["status"], self.v["status_msg"] = 1, "busy"
            if my_type in (1, 2, 5):
                if self.reject:
                    self.v["status"], self.v["status_msg"] = -1, "target outside workspace limits"
                else:
                    t_end = time.monotonic() + self.move_s
                    while time.monotonic() < t_end:
                        if not self.running:
                            return  # stopped mid-move: done_id is not set
                        if self.collide:
                            self.running = False  # motion supervision stops the program
                            return
                        time.sleep(0.005)
                    self.v["status"], self.v["status_msg"] = 0, "moved"
            else:
                self.v["status"], self.v["status_msg"] = 0, "vacuum set"
            self.v["done_id"] = my_id

    # ---- RWS
    def get(self, path):
        if path.startswith(SYM):
            return {"state": [{"value": str(self.v[path[len(SYM):].split("/")[0]])}]}
        if path == "/rw/panel/ctrl-state":
            return {"state": [{"ctrlstate": "motoron"}]}
        if path == "/rw/panel/opmode":
            return {"state": [{"opmode": "AUTO"}]}
        if path == "/rw/panel/speedratio":
            return {"state": [{"speedratio": str(self.speedratio)}]}
        if path == "/rw/rapid/execution":
            return {"state": [{"ctrlexecstate": "running" if self.running else "stopped"}]}
        if path.startswith("/rw/motionsystem/mechunits/ROB_1/robtarget"):
            return {"state": [dict(x="0", y="0", z="0", q1="1", q2="0", q3="0", q4="0", cf1="0", cf4="0", cf6="0", cfx="0")]}
        raise AssertionError(path)

    def post(self, path, data=None):
        if path.startswith(SYM):
            name, val = path[len(SYM):].split("/")[0], data["value"]
            self.v[name] = int(val) if name in ("cmd_id", "cmd_type") else val
        elif path == "/rw/rapid/execution/stop":
            self.stops += 1
            self.running = False
        elif not path.startswith("/rw/mastership"):
            raise AssertionError(path)
        return {}

    first_state = staticmethod(lambda d: d["state"][0])

    def edit_rights(self):
        from contextlib import nullcontext
        return nullcontext()


def robot(sim):
    r = ABBRobot.__new__(ABBRobot)
    r.rws, r.sym = sim, SYM.rstrip("/")
    return r


def raises(fn, text):
    try:
        fn()
    except RobotError as e:
        assert text in str(e), f"expected '{text}' in '{e}'"
        return str(e)
    raise AssertionError(f"no RobotError (expected '{text}')")


def test_normal_move_and_vacuum():
    sim = SimController()
    r = robot(sim)
    r.move(Pose(10, 0, 0), speed=50)
    r.vacuum(True)
    assert sim.v["done_id"] == sim.v["cmd_id"] == 2 and sim.v["status"] == 0


def test_move_requests_preserve_the_requested_speed():
    sim = SimController()
    r = robot(sim)
    r.move(Pose(10, 0, 0), speed=125)
    assert sim.v["cmd_speed"] == "125"

    r.move_joints([0, 0, 0, 0, 30, 0], speed=350)
    assert sim.v["cmd_speed"] == "350"


def test_rejection_is_an_error():
    r = robot(SimController(reject=True))
    raises(lambda: r.move(Pose(10, 0, 0)), "outside workspace")


def test_collision_stop_is_reported_at_once():
    sim = SimController(move_s=5.0)
    r = robot(sim)
    threading.Timer(0.3, lambda: setattr(sim, "collide", True)).start()
    t = time.monotonic()
    raises(lambda: r.move(Pose(10, 0, 0), timeout=60), "program stopped during command 1")
    assert time.monotonic() - t < 2.0, "waited for the timeout instead of noticing the stop"


def test_timeout_stops_the_program():
    sim = SimController(move_s=5.0)
    r = robot(sim)
    raises(lambda: r._command(2, 0.5, cmd_target="x", cmd_speed="50"), "not finished after")
    assert sim.stops == 1 and not sim.running


def test_old_bug_next_command_is_not_acked_by_the_previous():
    """Old failure: move N times out while still moving, N+1 is sent, N finishes and acknowledges N+1."""
    sim = SimController(move_s=1.0)
    r = robot(sim)
    sim.post(SYM + "cmd_type/data", {"value": "2"})
    sim.post(SYM + "cmd_id/data", {"value": "1"})  # a move another client started, still running
    time.sleep(0.1)
    raises(lambda: r.vacuum(True), "still running")  # refused, not silently queued
    time.sleep(1.2)
    r.vacuum(True)  # once 1 is done, the vacuum command runs as its own command
    assert sim.v["done_id"] == 2 and sim.v["status_msg"] == "vacuum set"


def test_restart_reports_pending_command_as_aborted():
    sim = SimController(move_s=5.0)
    r = robot(sim)
    raises(lambda: r._command(2, 0.3, cmd_target="x", cmd_speed="50"), "not finished")
    sim.start()  # PP reset + start
    assert sim.v["status"] == -2 and sim.v["done_id"] == sim.v["cmd_id"]
    sim.move_s = 0.1
    r.move(Pose(1, 0, 0))  # the next command works normally
    assert sim.v["status"] == 0


def test_timeout_grows_with_distance_and_run_speed():
    r = robot(SimController(speedratio=25))
    assert r._expected_s(450, 30) > 120  # 450 mm at 30 mm/s and 25 % run speed: 60 s nominal


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("pass", name)
