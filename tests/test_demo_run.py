"""Dry run of the whole demo (scripts/robot/row.sh demo) through the real command line, on a fake arm that
behaves like the GoFa after a contact: ABB stops the program and nothing moves until it is restarted.

The slot list and the open sides are read from row.sh itself, so this checks the run that is started at the robot.
"""
import json
import math
import re
import subprocess
from pathlib import Path

import pytest

from src.paving import pick3, place_teach, run
from src.paving.robot import fake
from src.paving.robot.base import Pose, RobotError, RobotState

ROOT = Path(__file__).resolve().parents[1]
ROW_SH = ROOT / "scripts/robot/row.sh"
PLAN = json.loads((ROOT / "plan/paving_plan.json").read_text())
STONES = {s["laying_order"]: s for s in PLAN["stones"] if "laying_order" in s}
Q_UPRIGHT, CONF_UPRIGHT = (0.5203, 0.4983, -0.4889, -0.4919), (-1, -1, -1, 0)     # taught plan_145
Q_LYING, CONF_LYING = (0.0112, -0.0123, 0.6924, 0.7213), (-1, 0, -1, 0)           # taught plan_148
PICK = Pose(-975.0, -339.0, -41.0, (0.4982, 0.5010, 0.5005, 0.5003), (-2, 0, -1, 0))
BOX = {"x": (-1500.0, 1050.0), "y": (-1100.0, 800.0), "z": (-320.0, 950.0)}


def demo_args():
    out = subprocess.run(["bash", "-c", f'set -- demo; eval "$(sed -n "/^case/,/^esac/p" {ROW_SH})"; echo "$L"; echo "$S"'],
                         capture_output=True, text=True, check=True).stdout.split()
    return out[0], out[1]


def bed(px, py):
    """Plan mm -> robot base, like the real bed: turned 181.4 deg, slot 144 at (-188.8, -620.7)."""
    c, s = math.cos(math.radians(1.4)), math.sin(math.radians(1.4))
    dx, dy = px - 2045.4, py - 1022.7
    return -188.8 - dx * c + dy * s, -620.7 - dy * c - dx * s


def positions(tmp_path, taught=(143, 144, 145, 146, 147, 148, 156, 157, 158)):
    store = {"row_pick": dict(x=-785.4, y=-141.4, z=-120.8, q=list(PICK.q), conf=list(PICK.conf))}
    for o in taught:
        s = STONES[o]
        x, y = bed(s["x_mm"], s["y_mm"])
        up = int(s["angle_deg"]) % 180 == 90
        store[f"plan_{o}"] = dict(x=x, y=y, z=-295.0, q=list(Q_UPRIGHT if up else Q_LYING),
                                  conf=list(CONF_UPRIGHT if up else CONF_LYING),
                                  note=f"gripper set by hand on plan stone {o} (x {s['x_mm']} y {s['y_mm']}, {s['angle_deg']} deg)")
    path = tmp_path / "positions.json"
    path.write_text(json.dumps(store))
    return path


class Gofa(fake.FakeRobot):
    """Fake arm with ABB's behaviour after a contact: the move stops short, the program is stopped, and every further
    move is refused until PP to PavingMain + start. stop(target, here) -> pose to stop at, or None."""
    def __init__(self, stop=lambda target, here: None):
        super().__init__(start=Pose(-900.0, -120.0, 390.0, PICK.q, PICK.conf), time_scale=0.0, verbose=False, limits=BOX)
        self.stop, self.running, self.restarts, self.holding, self.released_at = stop, True, 0, False, []

    def state(self):
        return RobotState(ctrl_state="motoron", op_mode="AUTO", rapid_running=self.running, extra={})

    def pp_to_routine(self, *_a, **_k):
        self.pp = True

    def start_program(self):
        assert getattr(self, "pp", False), "start without PP to PavingMain"
        self.running, self.pp, self.restarts = True, False, self.restarts + 1

    def move(self, target, speed=50.0, linear=True, timeout=60.0):
        if not self.running:
            raise RobotError("robot not ready: RAPID running=False")
        at = self.stop(target, self._pose)
        if at is not None:
            self._pose, self.running = at, False
            raise RobotError("program stopped during command 1 (collision, joint limit or Stop)")
        super().move(target, speed=speed, linear=linear)

    def vacuum(self, on):
        if self.holding and not on:
            self.released_at.append(self._pose)
        self.holding = on
        super().vacuum(on)


def run_demo(tmp_path, monkeypatch, robot, capsys):
    slots, sides = demo_args()
    monkeypatch.setattr(run, "connect", lambda fake=False, sim=None: robot)
    monkeypatch.setattr(run, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(run, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(pick3, "detector", lambda kind: None)
    monkeypatch.setattr(pick3, "camera_pick", lambda rb, store, save, **kw: (PICK, None))
    monkeypatch.setattr(place_teach, "key", lambda prompt: "y")           # the operator's 'held' key
    monkeypatch.setattr(place_teach.time, "sleep", lambda *_: None)
    monkeypatch.setattr(fake, "LIMITS", dict(BOX))
    n = len(slots.split(","))
    # exactly the arguments of row.sh
    rc = run.main(["row_pick", "plan_x", "-n", str(n), "--start", "0", "--place-list", slots, "--placer", "mixed",
                   "--open-sides", sides, "--pick-from-camera", "--picker", "depth-first", "--real", "--confirm", "none",
                   "--held-check", "ask", "--positions", str(positions(tmp_path))])
    log = json.loads(next((tmp_path / "logs").glob("*-real.json")).read_text())
    seats = place_teach.Seats(tmp_path / "positions.json")
    return rc, log, slots.split(","), seats, capsys.readouterr().out


def never_released_in_the_air(robot, seats, names):
    """Every release with a stone on the gripper happens at a seat (within 10 mm above it) or back at the pick spot."""
    spots = [seats.pose(n) for n in names]
    for p in robot.released_at:
        at_seat = any(math.hypot(p.x - s.x, p.y - s.y) < 6 and -1 <= p.z - s.z <= 10 for s in spots)
        at_pick = math.hypot(p.x - PICK.x, p.y - PICK.y) < 1 and abs(p.z - (PICK.z + run.FIRST_TOUCH_ABOVE_PRESSED)) < 1
        assert at_seat or at_pick, f"suction switched off in the air at ({p.x:.0f}, {p.y:.0f}, {p.z:.0f})"


def test_the_demo_list_is_the_one_agreed_with_johan():
    slots, sides = demo_args()
    names = slots.split(",")
    assert len(names) == len(set(names)) == 24
    upright = [n for n in names if int(STONES[int(n[5:])]["angle_deg"]) % 180 == 90]
    assert names[:11] == upright and len(upright) == 11                      # the upright stones come first
    assert {int(k.split(":")[0]) for k in sides.split(";")} == {int(n[5:]) for n in upright}   # only they slide


def test_whole_demo_runs_when_nothing_is_in_the_way(tmp_path, monkeypatch, capsys):
    robot = Gofa()
    rc, log, names, seats, out = run_demo(tmp_path, monkeypatch, robot, capsys)
    assert "PLAN REFUSED" not in out and "LEFT OUT" not in out
    assert rc == 0 and log["result"] == "done" and log["placed"] == 24
    assert len(robot.released_at) == 24 and not robot.holding
    never_released_in_the_air(robot, seats, names)


def test_lying_stones_that_do_not_go_down_are_put_back_and_the_run_goes_on(tmp_path, monkeypatch, capsys):
    seats_at = {}

    def stop(target, here):          # every press onto a lying slot is stopped 40 mm above the seat
        for name, s in seats_at.items():
            if math.hypot(target.x - s.x, target.y - s.y) < 6 and target.z <= s.z + 0.01 < here.z:
                return Pose(target.x + 1.0, target.y, s.z + 40.0, target.q, target.conf)
    robot = Gofa(stop)
    slots, _ = demo_args()
    pos = positions(tmp_path)
    all_seats = place_teach.Seats(pos)
    for n in slots.split(","):
        if int(STONES[int(n[5:])]["angle_deg"]) % 180 == 0:
            seats_at[n] = all_seats.pose(n)
    rc, log, names, seats, out = run_demo(tmp_path, monkeypatch, robot, capsys)
    results = [s["result"] for s in log["stones"]]
    assert rc == 0 and log["result"] == "done"
    assert results == ["placed"] * 11 + ["skipped"] * 13 and log["placed"] == 11
    assert robot.restarts == 13 * 3                       # three presses per stone, restarted after every stop
    assert not robot.holding
    never_released_in_the_air(robot, seats, names)
    assert all(ev.get("by") == "robot" for ev in log["placing"] if ev.get("skipped"))
    assert "_before_" not in pos.read_text()              # no seat was changed by a stone that did not go in


def test_one_touch_then_in_and_a_blocked_slide_is_skipped(tmp_path, monkeypatch, capsys):
    pos = positions(tmp_path)
    s0 = place_teach.Seats(pos)
    lying, upright = s0.pose("plan_146"), s0.pose("plan_171")
    touched = []

    def stop(target, here):
        if math.hypot(target.x - lying.x, target.y - lying.y) < 6 and target.z <= lying.z + 0.01 < here.z and not touched:
            touched.append(1)                                            # first press only: 6 mm above the seat
            return Pose(target.x + 1.0, target.y, lying.z + 6.0, target.q, target.conf)
        if (abs(target.z - (upright.z + 40.0)) < 0.5 and math.hypot(target.x - upright.x, target.y - upright.y) < 1
                and math.hypot(here.x - upright.x, here.y - upright.y) > 5 and abs(here.z - target.z) < 0.5):
            return Pose((target.x + here.x) / 2, (target.y + here.y) / 2 + 2.0, here.z, here.q, here.conf)   # slide blocked
    robot = Gofa(stop)
    rc, log, names, seats, out = run_demo(tmp_path, monkeypatch, robot, capsys)
    by_slot = dict(zip(names, (s["result"] for s in log["stones"])))
    assert rc == 0 and log["result"] == "done"
    assert by_slot["plan_146"] == "placed" and by_slot["plan_171"] == "skipped"
    assert sum(r == "placed" for r in by_slot.values()) == 23
    press = next(ev for ev in log["placing"] if ev["slot"] == "plan_146")
    assert press["presses"] == 2
    never_released_in_the_air(robot, seats, names)


def test_slots_outside_the_robots_box_are_left_out_and_the_rest_is_laid(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(BOX, "y", (-1000.0, 800.0))          # the box as it was widened on 29 Nov
    robot = Gofa()
    rc, log, names, seats, out = run_demo(tmp_path, monkeypatch, robot, capsys)
    left_out = re.findall(r"LEFT OUT, not laid: stone (\d+)", out)
    print("left out:", left_out)
    assert left_out, "the far row is outside a box that ends at y -1000"
    assert "PLAN REFUSED" not in out and rc == 0 and log["result"] == "done"
    assert log["placed"] + sum(s["result"] == "skipped" for s in log["stones"]) == 24 - len(left_out)
    never_released_in_the_air(robot, seats, names)
