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


class Sticky(Arm):
    """Arm whose descent is stopped (like ABB's collision supervision) at given heights above the seat, one per press;
    the contact pushes it 1 mm in +x. None = that press goes through."""
    def __init__(self, start, seat_z, stops):
        super().__init__(start)
        self.seat_z, self.stops, self.presses = seat_z, list(stops), 0

    def move(self, t, speed=50, linear=True):
        if t.z <= self.seat_z + 0.01 and self.p.z > t.z:          # a press down to the seat
            self.presses += 1
            stop = self.stops.pop(0) if self.stops else None
            if stop is not None:
                self.p = Pose(t.x + 1.0, t.y, self.seat_z + stop, t.q, t.conf)
                raise RobotError("program stopped during command (collision)")
        self.p = t


def _placer(tmp_path, monkeypatch, name, arm_of, operator=None, **kw):
    seats = _store(tmp_path)
    seat = seats.pose(name)
    arm = arm_of(seat)
    monkeypatch.setattr(place_teach.time, "sleep", lambda *_: None)
    if operator is not None:
        monkeypatch.setattr(place_teach, "key", lambda prompt: operator(prompt, arm, seat))
    events = []
    placer = place_teach.make_placer({}, [name], [seat], seats, {}, out=lambda *_: None, events=events, **kw)
    return placer, arm, seat, events, seats


def test_a_touch_is_not_the_end_the_stone_is_pressed_again(tmp_path, monkeypatch):
    start = lambda s: Sticky(Pose(s.x, s.y, s.z + 200, s.q, s.conf), s.z, [6.0, None])   # stopped once, then it goes in
    placer, arm, seat, events, _ = _placer(tmp_path, monkeypatch, "plan_1", start)
    assert placer(arm, seat.x, seat.y, seat.z - 17, seat.q, seat.conf) is None
    assert arm.presses == 2 and events[0]["presses"] == 2 and events[0]["seated"] and not arm.suction
    assert abs(arm.p.z - seat.z) < 0.1 and abs(arm.p.x - (seat.x + 1.5)) < 0.1     # pushed 1 mm: second press 1.5 mm that way


def test_pressed_to_the_limit_counts_as_seated_when_close_to_the_seat(tmp_path, monkeypatch):
    start = lambda s: Sticky(Pose(s.x, s.y, s.z + 200, s.q, s.conf), s.z, [7.0, 6.0, 5.0])   # ABB stops every press
    placer, arm, seat, events, _ = _placer(tmp_path, monkeypatch, "plan_1", start)
    placer(arm, seat.x, seat.y, seat.z - 17, seat.q, seat.conf)
    assert arm.presses == 3 and events[0]["at_limit"] and events[0]["above_mm"] == 5.0 and not arm.suction


def test_still_high_after_three_presses_asks_the_operator(tmp_path, monkeypatch):
    start = lambda s: Sticky(Pose(s.x, s.y, s.z + 200, s.q, s.conf), s.z, [40.0, 40.0, 40.0])
    asked = []

    def operator(prompt, arm, seat):
        asked.append(prompt)
        if "MANUAL" in prompt:
            assert arm.suction
            arm.p = seat
        return "y"
    placer, arm, seat, events, _ = _placer(tmp_path, monkeypatch, "plan_1", start, operator)
    placer(arm, seat.x, seat.y, seat.z - 17, seat.q, seat.conf)
    assert arm.presses == 3 and events[0]["taught_by_hand"] and "s = skip" not in asked[0]   # no pick known: no skip offered


def test_skip_puts_the_stone_back_where_it_was_picked_and_goes_on(tmp_path, monkeypatch):
    start = lambda s: Sticky(Pose(s.x, s.y, s.z + 200, s.q, s.conf), s.z, [40.0, 40.0, 40.0])
    pick = Pose(-960.0, -340.0, -41.0, Q, CONF)
    seen = []

    def operator(prompt, arm, seat):
        seen.append((prompt, arm.suction))
        return "s" if "MANUAL" in prompt else "y"
    placer, arm, seat, events, seats = _placer(tmp_path, monkeypatch, "plan_1", start, operator, last_pick=lambda x, y: pick)
    before = (tmp_path / "positions.json").read_text()
    assert placer(arm, seat.x, seat.y, seat.z - 17, seat.q, seat.conf) == "skipped"
    assert "s = skip" in seen[0][0] and all(on for _, on in seen)          # suction on at every question
    assert events[0] == dict(slot="plan_1", skipped=True, why=events[0]["why"])
    assert not arm.suction and (arm.p.x, arm.p.y) == (pick.x, pick.y) and arm.p.z > pick.z     # released on the pile, lifted
    assert (tmp_path / "positions.json").read_text() == before                                  # the slot's seat is untouched


def test_auto_skip_puts_the_stone_back_without_asking(tmp_path, monkeypatch):
    start = lambda s: Sticky(Pose(s.x, s.y, s.z + 200, s.q, s.conf), s.z, [40.0, 40.0, 40.0])
    pick = Pose(-960.0, -340.0, -41.0, Q, CONF)

    def operator(prompt, arm, seat):
        raise AssertionError("nobody is asked: " + prompt)
    placer, arm, seat, events, _ = _placer(tmp_path, monkeypatch, "plan_1", start, operator,
                                           last_pick=lambda x, y: pick, auto_skip=True)
    assert placer(arm, seat.x, seat.y, seat.z - 17, seat.q, seat.conf) == "skipped"
    assert arm.presses == 3 and events[0]["skipped"] and events[0]["by"] == "robot"
    assert not arm.suction and (arm.p.x, arm.p.y) == (pick.x, pick.y)


def test_auto_skip_asks_the_operator_when_the_arm_is_not_in_auto(tmp_path, monkeypatch):
    start = lambda s: Sticky(Pose(s.x, s.y, s.z + 200, s.q, s.conf), s.z, [40.0])
    asked = []

    def operator(prompt, arm, seat):
        asked.append(prompt)
        if "MANUAL" in prompt:
            arm.p = seat
        else:
            arm.mode = "AUTO"
        return "y"
    placer, arm, seat, events, _ = _placer(tmp_path, monkeypatch, "plan_1", start, operator,
                                           last_pick=lambda x, y: Pose(-960.0, -340.0, -41.0, Q, CONF), auto_skip=True)
    arm.mode = "MANR"                      # e.g. the enabling device was released: the arm cannot press again by itself
    placer(arm, seat.x, seat.y, seat.z - 17, seat.q, seat.conf)
    assert arm.presses == 1 and asked and events[0]["taught_by_hand"] and arm.suction is False


def test_without_a_sideways_push_the_next_press_is_on_the_same_spot(tmp_path, monkeypatch):
    """The slot is exactly one stone wide: a blind sideways step would put the stone onto the other neighbour."""
    class Straight(Sticky):
        def move(self, t, speed=50, linear=True):
            if t.z <= self.seat_z + 0.01 and self.p.z > t.z and self.stops and self.stops[0] is not None:
                self.presses += 1
                self.p = Pose(t.x, t.y, self.seat_z + self.stops.pop(0), t.q, t.conf)       # stopped, not pushed aside
                raise RobotError("program stopped during command (collision)")
            super().move(t, speed, linear)
    start = lambda s: Straight(Pose(s.x, s.y, s.z + 200, s.q, s.conf), s.z, [6.0, None])
    placer, arm, seat, events, _ = _placer(tmp_path, monkeypatch, "plan_1", start)
    placer(arm, seat.x, seat.y, seat.z - 17, seat.q, seat.conf)
    assert events[0]["presses"] == 2 and abs(arm.p.x - seat.x) < 0.01 and abs(arm.p.y - seat.y) < 0.01
