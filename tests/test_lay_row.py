"""scripts/lay_row.py against the fake robot: order of moves and suction calls, the no-drop rules, the held-check.

Run: .venv/bin/python -m pytest tests/test_lay_row.py -q
"""
import json
import time

import pytest

from src.paving import run as lay_row
from src.paving.robot import fake
from src.paving.robot.base import Pose, RobotError

Q_PICK, Q_PLACE = (0.0, 0.7, 0.7, 0.0), (0.0, 1.0, 0.0, 0.0)
PICK = Pose(-741.7, -335.0, -124.0, Q_PICK, (-2, 0, -3, 0))      # pressed height on the stack (28 Nov)
PLACE = Pose(100.0, -600.0, -277.0, Q_PLACE, (-1, 0, -2, 0))     # seated height on the bed
CARRY = 43.0                                                     # stack first touch -107 + 150


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)           # also the waits inside pick_tools.set_down
    monkeypatch.setattr(fake, "LIMITS", dict(lay_row.LAST_REAL_BOX))


def robot():
    return fake.FakeRobot(start=Pose(-600.0, -100.0, 0.0), time_scale=0.0, verbose=False)


def plan3(**kw):
    return lay_row.build_plan(PICK, PLACE, 3, place_dir=(0.0, 1.0), pick_dir=(0.0, -1.0), **kw)


def replay(r):
    """The fake's log with the tool position at every event: [(kind, value, speed, linear, (x, y, z) after)]."""
    pos, out = (-600.0, -100.0, 0.0), []
    for e in r.log:
        if e[0] == "move":
            before, pos = pos, (e[1].x, e[1].y, e[1].z)
            out.append(("move", before, e[2], e[3], pos))
        else:
            out.append(("vacuum", e[1], None, None, pos))
    return out


def test_plan_applies_pitch_layers_and_taught_direction():
    plan = lay_row.build_plan(PICK, PLACE, 4, place_dir=(0.0, 1.0), pick_dir=(0.0, -1.0), per_layer=2)
    assert [round(t["place"].y - PLACE.y) for t in plan] == [0, 200, 400, 600]
    assert all(t["place"].x == PLACE.x and t["place"].z == PLACE.z and t["place"].q == Q_PLACE for t in plan)
    assert [round(t["pick"].y - PICK.y) for t in plan] == [0, -198, 0, -198]
    assert [t["pick"].z for t in plan] == [-124.0, -124.0, -202.0, -202.0]          # one layer lower = 78 mm
    assert all(t["carry_z"] == CARRY for t in plan)
    # direction from a second taught pose: only x/y count, the length does not matter
    d = lay_row.direction(PLACE, toward=PLACE.moved(dx=300.0, dy=400.0, dz=55.0))
    assert d == pytest.approx((0.6, 0.8))
    p = lay_row.build_plan(PICK, PLACE, 2, place_dir=d, per_layer=1)[1]["place"]
    assert (p.x, p.y) == pytest.approx((PLACE.x + 120.0, PLACE.y + 160.0))
    # continuing a stopped row keeps the spots of the stones that are left
    assert [t["stone"] for t in plan3(start=1)] == [2, 3] and plan3(start=1)[0]["place"].y == PLACE.y + 200


def test_plan_needs_directions():
    with pytest.raises(SystemExit):
        lay_row.build_plan(PICK, PLACE, 2)
    with pytest.raises(SystemExit):
        lay_row.build_plan(PICK, PLACE, 2, place_dir=(0.0, 1.0))                      # two stones from one layer
    lay_row.build_plan(PICK, PLACE, 2, place_dir=(0.0, 1.0), per_layer=1)               # a column needs no pick dir


def test_one_stone_exact_sequence():
    r = robot()
    log = lay_row.run(r, lay_row.build_plan(PICK, PLACE, 1), out=lambda s: None)
    assert log["result"] == "done" and log["placed"] == 1
    got = [(e[0], round(e[4][0], 1), round(e[4][1], 1), round(e[4][2], 1), e[2], e[3]) if e[0] == "move"
           else ("vacuum", e[1]) for e in replay(r)]
    px, py, lx, ly = PICK.x, PICK.y, PLACE.x, PLACE.y
    assert got == [
        ("move", -600.0, -100.0, CARRY, 100.0, True),     # straight up, empty
        ("move", px, py, CARRY, 100.0, False),            # to above the pick spot, empty: asked 200, the fake's joint move caps at 100
        ("vacuum", False),                                # suction off before going down
        ("move", px, py, -74.0, 100.0, True),             # free air, empty (asked 120, the fake caps at 100)
        ("move", px, py, -118.0, 30.0, True),
        ("move", px, py, -124.0, 10.0, True),             # last 6 mm at 10 mm/s (demo speeds, 29 Nov 10:20)
        ("vacuum", True),
        ("move", px, py, -84.0, 80.0, True),              # lift 40 mm, held-check here
        ("move", px, py, CARRY, 80.0, True),              # straight up with the stone (80 mm/s, demo speeds)
        ("move", lx, ly, CARRY, 100.0, False),            # carry with the stone
        ("move", lx, ly, -247.0, 60.0, True),             # set_down: to 30 mm above the seat
        ("move", lx, ly, -277.0, 5.0, True),              # last 30 mm at 5 mm/s
        ("vacuum", False),                                # only now
        ("move", lx, ly, -217.0, 80.0, True),
        ("move", lx, ly, CARRY, 100.0, True),             # leave the row
    ]


def test_three_stones_no_drop_rules():
    r, checks = robot(), []
    log = lay_row.run(r, plan3(), held_check=lambda rob, info: checks.append((info["stone"], rob.pose().z)) or True,
                      out=lambda s: None)
    assert log["placed"] == 3 and [c[0] for c in checks] == [1, 2, 3]
    assert all(z == -84.0 for _, z in checks)                                         # asked after the lift
    ev, holding, releases = replay(r), False, []
    for i, (kind, a, speed, linear, pos) in enumerate(ev):
        if kind == "vacuum":
            if a:
                assert pos[2] == -124.0 and not holding, "suction on only at the pressed height"
                assert ev[i - 1][2] == 10.0 and ev[i - 1][1][2] == -118.0, "last 6 mm at 10 mm/s"
            elif holding:
                assert pos[2] == PLACE.z, f"suction off in the air at z {pos[2]}"
                assert ev[i - 1][2] == 5.0 and ev[i - 1][1][2] == PLACE.z + 30, "last 30 mm at 5 mm/s"
                releases.append(pos)
            else:
                assert ev[i + 1][0] == "move" and ev[i + 1][4][2] < pos[2], "empty suction-off comes before going down"
            holding = bool(a)
            continue
        before = a
        if (before[0], before[1]) != (pos[0], pos[1]):                                # sideways: only as a joint move,
            assert not linear and before[2] == pos[2] == CARRY, "sideways move below the carry height"  # after going up
        else:
            assert linear
        if holding and pos[2] > before[2]:
            assert speed <= 80.0, "lift with a stone faster than 80 mm/s"
        if holding and pos[2] < before[2]:
            assert speed <= 60.0                     # free air down to 30 mm above the seat (60 since 29 Nov)
    assert not holding
    assert [(p[0], p[1]) for p in releases] == [(100.0, -600.0), (100.0, -400.0), (100.0, -200.0)]   # 200 mm pitch
    picks = [e[4] for e in ev if e[0] == "vacuum" and e[1]]
    assert [(p[0], p[1]) for p in picks] == [(-741.7, -335.0), (-741.7, -533.0), (-741.7, -731.0)]   # 198 mm pitch


def test_stops_when_not_held():
    r = robot()
    log = lay_row.run(r, plan3(), held_check=lambda rob, info: info["stone"] != 2, out=lambda s: None)
    assert log["result"] == "not held" and log["placed"] == 1 and "suction_left_on" not in log
    assert [s["held_check"]["held"] for s in log["stones"]] == [True, False]          # stone 3 never started
    ev = replay(r)
    ons = [i for i, e in enumerate(ev) if e[0] == "vacuum" and e[1]]
    assert len(ons) == 2
    tail = ev[ons[1] + 1:]
    # lifted for the check, back down slowly to the seated height at the pick spot, suction off there, lift, stop
    assert [(e[0], e[4][2]) if e[0] == "move" else e[:2] for e in tail] == [
        ("move", -84.0), ("move", -107.0), ("vacuum", False), ("move", -74.0)]
    assert tail[1][2] == 5.0
    assert all((e[4][0], e[4][1]) == (-741.7, -533.0) for e in tail), "moved away from the pick spot with an empty gripper"


def test_operator_must_confirm_every_stone():
    r, asked = robot(), []
    log = lay_row.run(r, plan3(), confirm=lambda text: asked.append(text) or len(asked) < 3, out=lambda s: None)
    assert len(asked) == 3 and log["result"] == "stopped by operator" and log["placed"] == 2
    assert sum(1 for e in r.log if e == ("vacuum", True)) == 2
    r2 = robot()
    lay_row.run(r2, plan3(), confirm=lambda text: False, out=lambda s: None)
    assert r2.log == [], "something moved without the operator's yes"


def test_robot_error_with_a_stone_leaves_suction_on():
    class Stops(fake.FakeRobot):
        def move(self, target, speed=50.0, linear=True, timeout=60.0):
            if self._vacuum and not linear:
                raise RobotError("program stopped during command 9")
            super().move(target, speed, linear, timeout)

    r, said = Stops(start=Pose(-600.0, -100.0, 0.0), time_scale=0.0, verbose=False), []
    log = lay_row.run(r, plan3(), out=said.append)
    assert log["result"] == "robot error" and log["suction_left_on"] is True
    assert r.log[-2] == ("vacuum", True) or ("vacuum", False) not in r.log[r.log.index(("vacuum", True)):]
    assert any("SUCTION IS STILL ON" in s for s in said)


def test_plan_check_refuses_before_moving():
    r = lay_row.Recipe()
    assert lay_row.check_plan(plan3(), lay_row.LAST_REAL_BOX, r) == []
    bad = lay_row.check_plan(plan3(), {"x": (-1500, -300), "y": (-800, 800), "z": (50, 900)}, r)   # module defaults
    assert any("outside the robot's workspace box" in b for b in bad)
    assert any("carry height" in b for b in lay_row.check_plan(plan3(carry_z=-150.0), None, r))


def _positions(tmp_path):
    def entry(p):
        return {"x": p.x, "y": p.y, "z": p.z, "q": list(p.q), "conf": list(p.conf)}
    f = tmp_path / "positions.json"
    f.write_text(json.dumps({"row_pick": entry(PICK), "row_place": entry(PLACE),
                             "row_far": entry(PLACE.moved(dy=700.0, dz=40.0))}))
    return f


def test_command_line_fake_run_writes_log(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lay_row, "LOG_DIR", tmp_path / "logs")
    args = ["row_pick", "row_place", "-n", "2", "--place-dir", "row_far", "--pick-dir-xy", "0", "-1",
            "--positions", str(_positions(tmp_path))]
    assert lay_row.main(args + ["--dry-run"]) == 0
    assert not (tmp_path / "logs").exists() and "nothing moved" in capsys.readouterr().out
    assert lay_row.main(args) == 0
    out = capsys.readouterr().out
    assert out.index("carry z") < out.index("stone 1: pick"), "plan must be printed before anything moves"
    (f,) = (tmp_path / "logs").glob("*-fake.json")
    log = json.loads(f.read_text())
    assert log["result"] == "done" and log["placed"] == 2 and log["meta"]["robot"] == "fake"
    assert [t["place"]["y"] for t in log["plan"]] == [-600.0, -400.0]
    assert all(s["held_check"]["held"] and s["steps"] and "s" in s for s in log["stones"])


def test_real_run_asks_before_every_stone_and_for_the_held_check(tmp_path, monkeypatch, capsys):
    """--real with the connection replaced by the fake robot: prompts come from input()."""
    r, prompts = robot(), []
    monkeypatch.setattr(lay_row, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(lay_row, "connect", lambda fake=False, sim=None: r)
    answers = iter(["y", "y", "y", "n"])                 # start 1, held 1, start 2, held 2 -> no

    def fake_input(text):
        assert prompts or r.log == [], "moved before the first question"
        prompts.append(text)
        return next(answers)
    monkeypatch.setattr("builtins.input", fake_input)
    rc = lay_row.main(["row_pick", "row_place", "-n", "3", "--place-dir", "row_far", "--pick-dir-xy", "0", "-1",
                       "--positions", str(_positions(tmp_path)), "--real", "--confirm", "each"])
    assert rc == 2 and len(prompts) == 4
    assert "Start? [y/N]" in prompts[0] and "is the stone held? press y / n" in prompts[1]
    log = json.loads(next((tmp_path / "logs").glob("*-real.json")).read_text())
    assert log["result"] == "not held" and log["placed"] == 1 and log["stones"][1]["held_check"]["by"] == "held_ask"
    assert r.log[-2] == ("vacuum", False) and r.pose().z == -74.0


def test_real_run_asks_once_by_default(tmp_path, monkeypatch):
    """Default with --real: one question before the run, then only the held-check per stone."""
    r, prompts = robot(), []
    monkeypatch.setattr(lay_row, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(lay_row, "connect", lambda fake=False, sim=None: r)
    answers = iter(["y", "y", "n"])                      # start the run, held 1, held 2 -> no

    def fake_input(text):
        assert prompts or r.log == [], "moved before the first question"
        prompts.append(text)
        return next(answers)
    monkeypatch.setattr("builtins.input", fake_input)
    rc = lay_row.main(["row_pick", "row_place", "-n", "3", "--place-dir", "row_far", "--pick-dir-xy", "0", "-1",
                       "--positions", str(_positions(tmp_path)), "--real"])
    assert rc == 2 and len(prompts) == 3
    assert "3 stones" in prompts[0] and "Start? [y/N]" in prompts[0] and all("held" in p for p in prompts[1:])


def test_real_run_not_confirmed_moves_nothing(tmp_path, monkeypatch):
    r = robot()
    monkeypatch.setattr(lay_row, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(lay_row, "connect", lambda fake=False, sim=None: r)
    monkeypatch.setattr("builtins.input", lambda text: "n")
    rc = lay_row.main(["row_pick", "row_place", "-n", "2", "--place-dir", "row_far", "--pick-dir-xy", "0", "-1",
                       "--positions", str(_positions(tmp_path)), "--real"])
    assert rc == 2 and r.log == []


class TurningRobot(fake.FakeRobot):
    """A fake with joint 1: turn_joint1 swings the tool about the base axis, as the real arm does."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.j1 = 0.0

    def joints(self):
        return [self.j1, 0, 0, 0, 0, 0]

    def turn_joint1(self, delta_deg, speed=200.0):
        import math
        p = self._pose
        c, s_ = math.cos(math.radians(delta_deg)), math.sin(math.radians(delta_deg))
        self.j1 += delta_deg
        self.log.append(("turn", round(delta_deg, 1), speed))
        self._pose = Pose(c * p.x - s_ * p.y, s_ * p.x + c * p.y, p.z, p.q, p.conf)


def test_carry_turns_joint_1_only_between_the_sides():
    r = TurningRobot(start=Pose(-600.0, -100.0, 0.0), time_scale=0.0, verbose=False)
    log = lay_row.run(r, lay_row.build_plan(PICK, PLACE, 1), out=lambda s: None)
    assert log["result"] == "done"
    turns = [e for e in r.log if e[0] == "turn"]
    assert len(turns) == 2 and turns[0][2] == 400.0 and turns[1][2] == 250.0      # empty to the stack, loaded to the bed
    assert not any(e[0] == "move" and e[3] is False for e in r.log), "no free joint move when joint 1 can turn"
    i = r.log.index(turns[1])                                                     # the loaded carry
    before, after = r.log[i - 1], r.log[i + 1]
    assert before[0] == "move" and round(before[1].z, 1) == CARRY and after[0] == "move" and round(after[1].z, 1) == CARRY
    assert (round(after[1].x, 1), round(after[1].y, 1)) == (PLACE.x, PLACE.y)


def test_pick_provider_replaces_the_pick_and_none_stops(tmp_path):
    other = Pose(-900.0, 40.0, -124.0, Q_PICK, (-2, 0, -3, 0))
    r = robot()
    log = lay_row.run(r, lay_row.build_plan(PICK, PLACE, 1), out=lambda s: None, pick_provider=lambda rb, t: other,
                      box=lay_row.LAST_REAL_BOX)
    assert log["result"] == "done" and log["stones"][0]["pick_from_camera"]["x"] == -900.0
    assert any(e[0] == "move" and round(e[1].x) == -900 and round(e[1].z) == -124 for e in r.log)
    r2 = robot()
    log2 = lay_row.run(r2, lay_row.build_plan(PICK, PLACE, 1), out=lambda s: None, pick_provider=lambda rb, t: None)
    assert log2["result"] == "stopped by operator" and r2.log == []
    outside = Pose(-2000.0, 40.0, -124.0, Q_PICK, (-2, 0, -3, 0))
    r3 = robot()
    log3 = lay_row.run(r3, lay_row.build_plan(PICK, PLACE, 1), out=lambda s: None, pick_provider=lambda rb, t: outside,
                       box=lay_row.LAST_REAL_BOX)
    assert log3["result"] == "stopped by operator" and r3.log == []


def test_a_skipped_slot_is_not_counted_and_the_arm_does_not_go_back_to_it():
    """place_held returns "skipped" (the stone went back to the pile): no lift at the slot, the next stone follows."""
    r = robot()
    calls = []
    log = lay_row.run(r, lay_row.build_plan(PICK, PLACE, 2, place_dir=(0.0, 1.0), pick_dir=(0.0, -1.0)), out=lambda s: None,
                      place_held=lambda rb, x, y, *a, **k: calls.append((x, y)) or ("skipped" if len(calls) == 1 else None))
    assert log["result"] == "done" and [s["result"] for s in log["stones"]] == ["skipped", "placed"] and log["placed"] == 1
    steps = [s["step"] for s in log["stones"][0]["steps"]]
    assert "lift after release" not in steps and "lift after release" in [s["step"] for s in log["stones"][1]["steps"]]
