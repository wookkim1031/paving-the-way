"""capture: every shot gets a folder with meta.json (pose before/after, joints, state) and an index line.

Run: .venv/bin/python -m pytest tests/test_capture.py -q
"""
import json

from src.paving import capture
from src.paving.robot import fake
from src.paving.robot.base import Pose


def robot():
    return fake.FakeRobot(start=Pose(-600.0, -100.0, 50.0), time_scale=0.0, verbose=False)


def test_pose_only_shot(tmp_path):
    shot = capture.capture(robot(), tmp_path, "stack far", "first look")
    meta = json.loads((shot / "meta.json").read_text())
    assert shot.name.endswith("_stack_far")
    assert meta["robot_before"]["pose"]["x"] == -600.0
    assert len(meta["robot_before"]["joints_deg"]) == 6
    assert meta["robot_before"]["state"]["op_mode"] == "AUTO"
    assert meta["moved_during_shot_mm"] == 0.0
    assert meta["camera_files"] == [] and meta["camera_error"] is None
    line = json.loads((tmp_path / "index.jsonl").read_text().splitlines()[0])
    assert line["xyz"] == [-600.0, -100.0, 50.0] and line["note"] == "first look"


def test_camera_files_and_motion_during_shot(tmp_path):
    r = robot()

    def grabber(out):
        (out / "port0_rgb.jpg").write_bytes(b"x")
        r._pose = r._pose.moved(dz=5.0)          # arm drifts while the frame is taken
        return ["port0_rgb.jpg"]

    meta = json.loads((capture.capture(r, tmp_path, "bed", grabber=grabber) / "meta.json").read_text())
    assert meta["camera_files"] == ["port0_rgb.jpg"]
    assert meta["moved_during_shot_mm"] == 5.0


def test_camera_failure_keeps_pose(tmp_path):
    def broken(out):
        raise OSError("vision box unreachable")

    shot = capture.capture(robot(), tmp_path, "x", grabber=broken)
    meta = json.loads((shot / "meta.json").read_text())
    assert "unreachable" in meta["camera_error"]
    assert meta["robot_before"]["pose"] is not None


def test_robot_read_failure_keeps_shot(tmp_path):
    r = robot()
    r.joints = lambda: (_ for _ in ()).throw(RuntimeError("rws timeout"))
    meta = json.loads((capture.capture(r, tmp_path, "y") / "meta.json").read_text())
    assert meta["robot_before"]["joints_deg"] is None
    assert "rws timeout" in meta["robot_before"]["errors"]["joints_deg"]


class Scripted:
    """Fake robot whose pose follows a script, one entry per pose() call during the watch loop."""
    def __init__(self, zs):
        self.r, self.zs = robot(), list(zs)

    def pose(self):
        if self.zs:
            self.r._pose = Pose(-600.0, -100.0, self.zs.pop(0))
        return self.r._pose

    def __getattr__(self, name):
        return getattr(self.r, name)


def run_watch(tmp_path, zs, **kw):
    t = [0.0]
    sleep = lambda s: t.__setitem__(0, t[0] + s)
    r = Scripted(zs)
    n = capture.watch(r, tmp_path, period=0.5, sleep=sleep, clock=lambda: t[0],
                                max_polls=len(zs) + 4, **kw)
    labels = [json.loads(l)["label"] for l in (tmp_path / "index.jsonl").read_text().splitlines()]
    return n, labels


def test_watch_shoots_when_arm_rests_after_a_move(tmp_path):
    # start shot reads pose twice + loop start once; then down 100 mm in steps, then still
    zs = [50, 50, 50, 50, 30, 10, -10, -30, -50, -50, -50, -50, -50, -50, -50]
    n, labels = run_watch(tmp_path, zs)
    assert labels[0] == "auto_start"
    assert labels[1:] == ["auto_rest_z-50"]
    assert len((tmp_path / "track.jsonl").read_text().splitlines()) >= 10


def test_watch_ignores_jitter(tmp_path):
    zs = [50] * 4 + [50.5, 50, 50.4, 50, 50.3] * 3
    n, labels = run_watch(tmp_path, zs)
    assert labels == ["auto_start"]


def test_watch_timed_shots(tmp_path):
    n, labels = run_watch(tmp_path, [50] * 20, every_s=3.0)
    assert labels.count("auto_timed") >= 2


def test_same_second_same_label_gets_new_folder(tmp_path):
    a = capture.capture(robot(), tmp_path, "z")
    b = capture.capture(robot(), tmp_path, "z")
    assert a != b and len((tmp_path / "index.jsonl").read_text().splitlines()) == 2
