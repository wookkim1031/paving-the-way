"""place_teach: predicted seats, straight-down placing, and the hand-taught seat after a failed set-down."""
import json
import math

from src.paving import place_teach
from src.paving.robot import Pose, RobotError

Q = (0.0234, 0.0314, -0.7089, -0.7042)
CONF = (-1, 0, -2, 0)


def _store(tmp_path):
    """Four taught slots on a plan rotated 180 deg in the base (like the real bed), notes as the robot writes them."""
    plan = {"stones": [dict(laying_order=o, x_mm=x, y_mm=y, angle_deg=a) for o, x, y, a in
                       [(1, 1000.0, 1000.0, 0), (2, 1200.0, 1000.0, 0), (3, 1000.0, 1200.0, 0), (4, 1200.0, 1200.0, 0),
                        (5, 1400.0, 1100.0, 0)]]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    store = {}
    for o, x, y, _ in [(1, 1000.0, 1000.0, 0), (2, 1200.0, 1000.0, 0), (3, 1000.0, 1200.0, 0), (4, 1200.0, 1200.0, 0)]:
        store[f"plan_{o}"] = dict(x=2000.0 - x, y=-y + 400.0, z=-290.0, q=list(Q), conf=list(CONF),
                                  note=f"28 Nov: gripper set by hand on plan stone {o} (x {x} y {y}, 0 deg)")
    (tmp_path / "positions.json").write_text(json.dumps(store))
    return place_teach.Seats(tmp_path / "positions.json", tmp_path / "plan.json")


class Arm:
    """Fake arm: moves succeed unless a move goes below block_z (then it stops there, like a collision)."""
    def __init__(self, start, block_z=None):
        self.p, self.block_z, self.suction, self.mode = start, block_z, True, "AUTO"

    def pose(self):
        return self.p

    def joints(self):
        return [0.0] * 6

    def move(self, t, speed=50, linear=True):
        if self.block_z is not None and t.z < self.block_z:
            self.p = Pose(t.x, t.y, self.block_z, t.q, t.conf)
            raise RobotError("program stopped during command (collision)")
        self.p = t

    def vacuum(self, on):
        self.suction = on

    def state(self):
        return type("S", (), dict(op_mode=self.mode, ctrl_state="motoron", rapid_running=True))()


def test_untaught_slot_is_predicted_from_the_bed_fit(tmp_path):
    seats = _store(tmp_path)
    p = seats.pose("plan_5")
    assert not seats.taught("plan_5")
    assert math.dist((p.x, p.y), (2000 - 1400, -1100 + 400)) < 1.0


def test_straight_down_seats_and_releases_only_through_the_placer(tmp_path):
    seats = _store(tmp_path)
    seat = seats.pose("plan_1")
    arm = Arm(Pose(seat.x, seat.y, seat.z + 200, seat.q, seat.conf))
    events = []
    placer = place_teach.make_placer({}, ["plan_1"], [seat], seats, {}, out=lambda *_: None, events=events)
    placer(arm, seat.x, seat.y, seat.z - 17, seat.q, seat.conf)
    assert events[0]["seated"] and not arm.suction
    assert math.dist((arm.p.x, arm.p.y, arm.p.z), (seat.x, seat.y, seat.z)) < 0.1


def test_failed_set_down_is_taught_by_hand_saved_and_refit(tmp_path, monkeypatch):
    seats = _store(tmp_path)
    seat = seats.pose("plan_2")
    arm = Arm(Pose(seat.x, seat.y, seat.z + 200, seat.q, seat.conf), block_z=seat.z + 40)   # hits a neighbour
    hand = Pose(seat.x + 4.5, seat.y + 3.8, seat.z - 1.1, seat.q, seat.conf)
    steps = iter(["manual", "auto"])

    def operator(_prompt):
        if next(steps) == "manual":
            assert arm.suction, "suction must stay on until the stone is seated"
            arm.p = hand                   # the operator guides the stone into its seat
        return "y"
    monkeypatch.setattr(place_teach, "key", operator)
    monkeypatch.setattr(place_teach.time, "sleep", lambda *_: None)
    events = []
    placer = place_teach.make_placer({}, ["plan_2"], [seat], seats, {}, out=lambda *_: None, events=events)
    placer(arm, seat.x, seat.y, seat.z - 17, seat.q, seat.conf)
    ev = events[0]
    assert ev["taught_by_hand"] and ev["shift_mm"] == [4.5, 3.8, -1.1]
    assert not arm.suction and arm.p.z > hand.z + 50                 # released at the hand seat, then lifted
    store = json.loads((tmp_path / "positions.json").read_text())
    assert math.isclose(store["plan_2"]["x"], hand.x) and ev["backup"] in store
    assert "plan stone 2 (x 1200.0 y 1000.0, 0 deg)" in store["plan_2"]["note"]   # stays in the bed fit
    assert len(seats.rows) == 4


def test_no_release_when_the_switch_to_auto_moved_the_arm(tmp_path, monkeypatch):
    seats = _store(tmp_path)
    seat = seats.pose("plan_3")
    arm = Arm(Pose(seat.x, seat.y, seat.z + 200, seat.q, seat.conf), block_z=seat.z + 40)
    steps = iter(["manual", "auto"])

    def operator(_prompt):
        if next(steps) == "manual":
            arm.p = seat                                      # seated by hand
        else:
            arm.p = Pose(arm.p.x + 10, arm.p.y, arm.p.z, arm.p.q, arm.p.conf)
        return "y"
    monkeypatch.setattr(place_teach, "key", operator)
    monkeypatch.setattr(place_teach.time, "sleep", lambda *_: None)
    placer = place_teach.make_placer({}, ["plan_3"], [seat], seats, {}, out=lambda *_: None)
    try:
        placer(arm, seat.x, seat.y, seat.z - 17, seat.q, seat.conf)
        raise AssertionError("should refuse")
    except RobotError:
        pass
    assert arm.suction


def test_hand_seat_is_not_saved_while_the_stone_is_still_up(tmp_path, monkeypatch):
    seats = _store(tmp_path)
    seat = seats.pose("plan_4")
    arm = Arm(Pose(seat.x, seat.y, seat.z + 200, seat.q, seat.conf), block_z=seat.z + 40)
    steps = iter(["too early", "seated", "auto"])

    def operator(_prompt):
        step = next(steps)
        if step == "too early":
            arm.p = Pose(seat.x, seat.y, seat.z + 60, seat.q, seat.conf)   # key pressed before the stone is down
        elif step == "seated":
            arm.p = seat
        return "y"
    monkeypatch.setattr(place_teach, "key", operator)
    monkeypatch.setattr(place_teach.time, "sleep", lambda *_: None)
    placer = place_teach.make_placer({}, ["plan_4"], [seat], seats, {}, out=lambda *_: None)
    placer(arm, seat.x, seat.y, seat.z - 17, seat.q, seat.conf)
    store = json.loads((tmp_path / "positions.json").read_text())
    assert abs(store["plan_4"]["z"] - seat.z) < 1 and not arm.suction
