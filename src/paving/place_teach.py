"""Placing that learns from the operator, like learn-grip does for picking (Johan, 29 Nov).

`scripts/paving.py row ... --place-list plan_137,plan_143,... --placer mixed --open-sides "143:1,-1;145:1,-1"`

Per slot:
- slots named in --open-sides (corner slots, two laid neighbours) go in with Dongyoon's run5 diagonal slide;
- all other slots go STRAIGHT DOWN onto the seat (last 30 mm at 5 mm/s), release only when within 2 mm;
- a slot not taught yet (no plan_NNN in the positions file) gets its seat from the bed fit of all taught slots
  (learn_place: plan mm -> robot base);
- when a set-down touches something or does not seat: the suction stays ON, the operator switches to MANUAL and guides
  the stone into its seat by hand, presses a key STILL IN MANUAL (the pose is read there: the switch to Auto shifts it),
  then Auto + motors on and a key again. The seat is saved as plan_NNN (old one kept as plan_NNN_before_HHMM), the
  suction goes off only if the switch moved the tool < 3 mm, and the bed fit is redone so the next untaught slots move
  with it. Only the final pose is recorded, never the path.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

from . import learn_place
from .robot import Pose, RobotError

ROOT = Path(__file__).resolve().parents[2]
PLAN_JSON = ROOT / "plan" / "paving_plan.json"
SEATED_TOL_MM = 2.0
AUTO_SHIFT_TOL_MM = 3.0
PRESS_TRIES = 3            # presses before the operator is asked
PRESS_SHIFT_MAX_MM = 2.0   # largest sideways step between presses. The plan has no joint gap: a lying slot is exactly
                           # one stone wide, so a blind step would put the stone onto the other neighbour
PRESSED_IN_MM = 10.0       # ends this close above the seat after the last press: pressed in, release


# ---------------------------------------------------------------- operator keys
def key(prompt: str) -> str:
    """One key, no Enter. Earlier typing is thrown away first (29 Nov: a buffered Enter answered 'not held')."""
    try:
        tty_ok = sys.stdin.isatty()
    except Exception:
        tty_ok = False
    if not tty_ok:                          # tests, pipes: a normal line
        ch = (input(prompt).strip() or "\n")[:1]
        return ch.lower()
    sys.stdout.write(prompt)
    sys.stdout.flush()
    try:
        import termios
        import tty
        fd = sys.stdin.fileno()
        termios.tcflush(fd, termios.TCIFLUSH)
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            ch = sys.stdin.read(1)
            while ch in ("\r", "\n", " "):    # 29 Nov 10:16: an Enter still on the way answered 'not held'
                ch = sys.stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
    except Exception:                       # terminal without termios: a normal line
        ch = (sys.stdin.readline() or "\n")[:1]
    print(ch if ch.strip() else "")
    if ch == "\x03":
        raise KeyboardInterrupt
    return ch.lower()


def held_key(robot, info) -> bool:
    """Held-check by one key: y = held, anything else = not held (the gripper then goes back down first)."""
    return key(f"stone {info['stone']}: is the stone held? press y / n ") == "y"


def ask_key(text: str) -> bool:
    return key(text + " press y / n ") == "y"


# ---------------------------------------------------------------- seats
def slot_number(name: str) -> int:
    return int(name.split("_")[-1])


class Seats:
    """Seat pose per plan slot: taught (positions file) or predicted from the bed fit of the taught ones."""

    def __init__(self, positions: Path, plan_json: Path = PLAN_JSON):
        self.positions = Path(positions)
        self.plan = learn_place.plan_stones(plan_json) if Path(plan_json).exists() else {}
        self.refit()

    def refit(self) -> None:
        self.store = json.loads(self.positions.read_text())
        # only the slots themselves: backups (plan_148_before_0715 ...) keep their plan note but are old seats
        self.rows = [r for r in learn_place.taught_slots(self.store) if re.fullmatch(r"plan_\d+", r["name"])]
        self.fit = learn_place.fit_bed(self.rows) if len(self.rows) >= 4 else None

    def taught(self, name: str) -> bool:
        return name in self.store

    def pose(self, name: str) -> Pose:
        if name in self.store:
            v = self.store[name]
            return Pose(v["x"], v["y"], v["z"], tuple(v["q"]), tuple(v["conf"]))
        s = self.plan.get(slot_number(name))
        if s is None or self.fit is None:
            raise SystemExit(f"{name}: not taught and not predictable (plan stone missing or fewer than 4 taught slots)")
        return learn_place.predict(self.fit, self.rows, float(s["x_mm"]), float(s["y_mm"]), int(s["angle_deg"]) % 180)

    def note(self, name: str, text: str) -> str:
        """Keep 'plan stone N (..., x X y Y, A deg)' in the note: learn_place reads the plan position from it."""
        s = self.plan.get(slot_number(name))
        where = (f"plan stone {slot_number(name)} (x {float(s['x_mm']):.1f} y {float(s['y_mm']):.1f}, "
                 f"{int(s['angle_deg'])} deg)") if s else ""
        return f"{time.strftime('%d %b %H:%M')}: {text}; {where}".strip()

    def save(self, name: str, p: Pose, joints, text: str) -> str:
        store = json.loads(self.positions.read_text())
        backup = None
        if name in store:
            backup = f"{name}_before_{time.strftime('%H%M')}"
            store[backup] = store[name]
        store[name] = dict(x=p.x, y=p.y, z=p.z, q=list(p.q), conf=list(p.conf), joints=list(joints or []),
                           saved=time.strftime("%Y-%m-%d %H:%M"), note=self.note(name, text))
        self.positions.write_text(json.dumps(store, indent=2))
        self.refit()
        return backup


# ---------------------------------------------------------------- set-down
def straight_down(robot, seat: Pose, approach_speed: float = 60.0) -> None:
    """Straight down onto the seat: free air to 30 mm above it, last 30 mm at 5 mm/s. Raises RobotError if it stops
    or does not reach the seat within SEATED_TOL_MM. Does NOT release."""
    here = robot.pose()
    if here.z > seat.z + 30:
        robot.move(Pose(seat.x, seat.y, seat.z + 30, seat.q, seat.conf), speed=approach_speed, linear=True)
    robot.move(seat, speed=5, linear=True)
    time.sleep(0.5)
    p = robot.pose()
    d = math.dist((p.x, p.y, p.z), (seat.x, seat.y, seat.z))
    if d > SEATED_TOL_MM:
        raise RobotError(f"not seated: tool {d:.1f} mm from the seat")


def press_down(robot, seat: Pose, tries: int = PRESS_TRIES, out=print, approach_speed: float = 60.0) -> dict:
    """Straight down until the seat is reached or ABB's collision supervision stops the arm, up to TRIES presses.
    A touch is not the end (Johan, 29 Nov): after a stop the program is restarted, the stone is lifted 4 mm, moved the
    way the contact pushed it (1.5 x the arm's deflection, at most 2 mm; not at all without a readable push), and
    pressed again. The controller's own limit decides how hard; it is not changed
    here. Returns {'above_mm': how far above the seat the tool ended, 'presses': n}; raises RobotError when the stone
    ends more than PRESSED_IN_MM above the seat, or the arm cannot be restarted. Does NOT release."""
    xy = (seat.x, seat.y)
    above = None
    for n in range(1, tries + 1):
        try:
            here = robot.pose()
            if n == 1 and here.z > seat.z + 30:
                robot.move(Pose(xy[0], xy[1], seat.z + 30, seat.q, seat.conf), speed=approach_speed, linear=True)
            robot.move(Pose(xy[0], xy[1], seat.z, seat.q, seat.conf), speed=5 if n == 1 else 3, linear=True)
        except RobotError as e:
            st = robot.state()
            if st.op_mode.upper() != "AUTO" or st.ctrl_state != "motoron":
                raise RobotError(f"{e} (controller {st.ctrl_state}, {st.op_mode}: cannot press again)") from e
            p = robot.pose()
            above = p.z - seat.z
            out(f"  press {n}: ABB stopped the arm {above:.1f} mm above the seat")
            restart_program(robot)
            if n == tries:
                break
            push = (p.x - xy[0], p.y - xy[1])                       # the contact pushed the arm this way
            d = math.hypot(*push)
            if d > 0.3:       # follow the push, 1.5 x as far as the arm gave way; no readable push: same spot again
                k = min(PRESS_SHIFT_MAX_MM, max(0.5, 1.5 * d)) / d
                xy = (xy[0] + push[0] * k, xy[1] + push[1] * k)
            robot.move(Pose(p.x, p.y, p.z + 4.0, seat.q, seat.conf), speed=10, linear=True)
            robot.move(Pose(xy[0], xy[1], p.z + 4.0, seat.q, seat.conf), speed=10, linear=True)
            continue
        time.sleep(0.5)
        above = robot.pose().z - seat.z
        return dict(above_mm=round(above, 1), presses=n)
    if above is not None and above <= PRESSED_IN_MM:
        out(f"  pressed to the controller's limit: {above:.1f} mm above the seat, counted as seated")
        return dict(above_mm=round(above, 1), presses=tries, at_limit=True)
    raise RobotError(f"not seated after {tries} presses: tool {above:.1f} mm above the seat")


def restart_program(robot) -> None:
    st = robot.state()
    if not st.rapid_running:
        robot.pp_to_routine("PavingMain", "PavingServer")   # never Play: PP to PavingMain avoids the regain move
        robot.start_program()
        time.sleep(2)


def wait_for_auto(robot, seconds: int = 120) -> None:
    for _ in range(seconds):
        st = robot.state()
        if st.op_mode.upper() == "AUTO" and st.ctrl_state == "motoron":
            return
        time.sleep(1)


def skip_slot(robot, name: str, why: str, put_back, ask, out=print) -> dict:
    """The stone cannot be seated in this slot: the robot carries it back to where it picked it, sets it down there and
    goes on with the next slot. The suction stays on until the stone stands on the pile again."""
    ask(f"  Skipping {name}. Hands off the stone, Auto + motors on (no Play), then press any key ")
    wait_for_auto(robot)
    restart_program(robot)
    put_back(robot)
    out(f"  {name} skipped: the stone is back on the pile")
    return dict(slot=name, skipped=True, why=why)


def teach_by_hand(robot, name: str, seats: Seats, why: str, ask=None, out=print, put_back=None) -> dict:
    """The set-down failed with the stone still on the gripper (suction ON). The operator seats it by hand; the final
    pose is saved as the slot, then released. Returns what happened (for the log)."""
    ask = ask or key
    planned = seats.pose(name)
    out(f"\n{name}: set-down failed ({why}). SUCTION STAYS ON.")
    or_skip = ", or s = skip this slot (the stone goes back to the pile)" if put_back is not None else ""
    if ask(f"  Switch to MANUAL, guide the stone into its seat by hand. Seated? STILL IN MANUAL press any key{or_skip} "
           ) == "s" and put_back is not None:
        return skip_slot(robot, name, why, put_back, ask, out)
    got = robot.pose()
    try:
        joints = robot.joints()
    except Exception:
        joints = []
    shift = (got.x - planned.x, got.y - planned.y, got.z - planned.z)
    out(f"  seat read in manual: ({got.x:.1f}, {got.y:.1f}, {got.z:.1f}), "
        f"{shift[0]:+.1f} / {shift[1]:+.1f} / {shift[2]:+.1f} mm from the {'taught' if seats.taught(name) else 'predicted'} seat")
    while abs(shift[2]) > 25:     # 29 Nov 10:11: read 60 mm above the seat (stone not down yet) and released there
        if ask(f"  The tool is {shift[2]:+.0f} mm from the seat height: the stone is not seated. Guide it all the way "
               f"down, STILL IN MANUAL press any key{or_skip} ") == "s" and put_back is not None:
            return skip_slot(robot, name, why, put_back, ask, out)
        got = robot.pose()
        shift = (got.x - planned.x, got.y - planned.y, got.z - planned.z)
    backup = seats.save(name, got, joints, "seated pose taught by hand after a failed set-down (final pose only, read in manual)")
    out(f"  saved as {name}" + (f" (old one kept as {backup})" if backup else ""))
    ask("  Now Auto + motors on (no Play), then press any key ")
    wait_for_auto(robot, 60)
    restart_program(robot)
    after = robot.pose()
    moved = math.dist((got.x, got.y, got.z), (after.x, after.y, after.z))
    out(f"  the switch to Auto moved the tool {moved:.1f} mm")
    if moved > AUTO_SHIFT_TOL_MM:
        raise RobotError(f"tool moved {moved:.1f} mm on the switch to Auto: not releasing (suction still on)")
    robot.vacuum(False)
    time.sleep(1.0)
    robot.move(Pose(after.x, after.y, after.z + 60, after.q, after.conf), speed=20, linear=True)
    return dict(slot=name, taught_by_hand=True, shift_mm=[round(v, 1) for v in shift], backup=backup, why=why)


def make_placer(robot_box: dict, names: list, plan_places: list, seats: Seats, sides: dict, ask=ask_key,
                out=print, events: list | None = None, last_pick=None, recipe=None, auto_skip: bool = False):
    """place_held hook for run.run(): finds the slot from the planned pose, places it diagonally (run5) or presses it
    straight down, and on failure lets the operator teach the seat by hand or skip the slot.
    last_pick(x, y): the pose the stone now held for the slot at x, y was picked at; with it a slot can be skipped
    (the stone goes back there). auto_skip: when the stone does not go in after the presses, do not ask: put it back
    and go on with the next slot (Johan, 29 Nov); the operator is only asked if the arm cannot do that by itself.
    Returns "skipped" for a skipped slot, so the runner does not lift at the slot."""
    from . import run5_demo
    by_xy = {(round(p.x, 1), round(p.y, 1)): n for n, p in zip(names, plan_places)}
    events = events if events is not None else []

    def place_held(robot, x, y, touch_z, q, conf, **_kw):
        name = by_xy.get((round(x, 1), round(y, 1)))
        if name is None:
            raise RobotError(f"no slot planned at ({x:.1f}, {y:.1f})")
        seat = seats.pose(name)                          # re-read: an earlier hand-taught slot may have moved the fit
        order = slot_number(name)
        how = "diagonal" if order in sides else "straight down"
        out(f"{name}: {how} onto ({seat.x:.1f}, {seat.y:.1f}, {seat.z:.1f}), "
            f"{'taught' if seats.taught(name) else 'predicted from the bed fit'}")
        try:
            if order in sides:
                slide = (*run5_demo.stage_offset(seat, sides[order]), run5_demo.ABOVE_BEDDING_MM)
                run5_demo.place_paver(robot, seat, slide, robot_box, ask, record=lambda *a, **k: None)
                events.append(dict(slot=name, how=how, seated=True, taught=seats.taught(name)))
            else:
                pressed = press_down(robot, seat, out=out)
                robot.vacuum(False)
                time.sleep(1.0)
                events.append(dict(slot=name, how=how, seated=True, taught=seats.taught(name), **pressed))
        except (RobotError, ValueError) as e:
            pick = last_pick(x, y) if last_pick is not None else None
            put_back = (lambda rb: return_to_pick(rb, pick, seat, recipe, out)) if pick is not None else None
            st = robot.state()
            if auto_skip and put_back is not None and st.op_mode.upper() == "AUTO" and st.ctrl_state == "motoron":
                out(f"\n{name}: does not go in ({e}). Back to the pile with it, next slot.")
                restart_program(robot)
                put_back(robot)
                events.append(dict(slot=name, skipped=True, why=str(e), by="robot"))
                return "skipped"
            ev = teach_by_hand(robot, name, seats, str(e), out=out, put_back=put_back)
            events.append(ev)
            if ev.get("skipped"):
                return "skipped"

    return place_held


def return_to_pick(robot, pick: Pose, seat: Pose, recipe=None, out=print) -> None:
    """Carry the held stone back to where it was picked and set it down there: the same put-back the runner uses when
    a stone is 'not held'. First 30 mm straight up at 10 mm/s, in case the stone sits between its neighbours."""
    from . import run
    recipe = recipe or run.Recipe()
    here = robot.pose()
    robot.move(Pose(here.x, here.y, here.z + 30.0, here.q, here.conf), speed=10, linear=True)
    carry_z = max(pick.z + run.FIRST_TOUCH_ABOVE_PRESSED + 150.0, seat.z + 150.0)
    run.go_above(robot, pick, carry_z, recipe, True, lambda step, fn: (out("  " + step), fn()))
    run.set_down(robot, pick.x, pick.y, pick.z, pick.q, pick.conf)
    robot.move(Pose(pick.x, pick.y, pick.z + recipe.hover, pick.q, pick.conf), speed=recipe.lift_speed, linear=True)


# ---------------------------------------------------------------- command line: teach one slot by hand
def main(argv=None) -> int:
    """python -m paving.place_teach teach plan_137   (stone seated by hand, controller still in MANUAL)
    python -m paving.place_teach show plan_137,plan_160   (taught or predicted seat, no robot move)"""
    import argparse
    from .config import POSITIONS
    ap = argparse.ArgumentParser(prog="place_teach", description=main.__doc__)
    ap.add_argument("action", choices=["teach", "show"])
    ap.add_argument("slots", help="plan_NNN[,plan_NNN...]")
    ap.add_argument("--positions", type=Path, default=POSITIONS)
    a = ap.parse_args(argv)
    seats = Seats(a.positions)
    names = [n.strip() for n in a.slots.split(",") if n.strip()]
    if a.action == "show":
        for n in names:
            p = seats.pose(n)
            print(f"{n}: ({p.x:.1f}, {p.y:.1f}, {p.z:.1f}) {'taught' if seats.taught(n) else 'predicted'}")
        return 0
    from .robot import connect
    robot = connect()
    try:
        name = names[0]
        before = seats.pose(name) if (seats.taught(name) or seats.fit is not None) else None
        got = robot.pose()
        backup = seats.save(name, got, robot.joints(), "seated pose taught by hand (final pose only, read in manual)")
        print(f"{name} saved: ({got.x:.1f}, {got.y:.1f}, {got.z:.1f})" + (f", old one kept as {backup}" if backup else ""))
        if before is not None:
            print(f"  {got.x - before.x:+.1f} / {got.y - before.y:+.1f} / {got.z - before.z:+.1f} mm from the "
                  f"{'old taught' if backup else 'predicted'} seat")
    finally:
        robot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
