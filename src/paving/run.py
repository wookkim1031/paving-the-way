"""Lay a straight row of stones from TAUGHT positions: no camera, a held-check after every lift.

    python3 scripts/paving.py row row_pick row_place -n 3 --place-dir-xy 0 1 --pick-dir-xy 0 -1 --dry-run
    python3 scripts/paving.py row row_pick row_place -n 3 --place-dir row_place_far --pick-dir-xy 0 -1          fake robot
    python3 scripts/paving.py row row_pick row_place -n 3 --place-dir row_place_far --pick-dir-xy 0 -1 --real   the GoFa

What the two taught positions mean (save them with scripts/positions.py save <name>; tool0, base frame):
    PICK   tool pose at the PRESSED grip height on the first stone of the stack's top layer (cups pressed about
           17 mm past first touch; -124 on 28 Nov). Taught at first touch instead? Add --pick-z-offset -17.
    PLACE  tool pose with the held stone SEATED at the first spot of the row (stone resting, not pressed). This
           is the height where suction is switched off. Taught higher/lower? Use --place-z-offset.
Stone i is picked at PICK + column * 198 mm along the pick direction and one layer (78 mm) lower after every
--per-layer stones, and set down at PLACE + i * 200 mm along the place direction. A direction is either a third
taught position (direction = from the first pose toward it, in x/y) or two numbers (--..-dir-xy dx dy).

Per stone (rules from calibration/grasp.json, learned on the robot 28 Nov):
    straight up to the carry height -> carry (joint 1 turn) to above the pick spot -> suction OFF -> down (15 mm/s, last
    6 mm at 5 mm/s) to the pressed height -> suction ON -> wait 2.5 s -> lift 40 mm at 20 mm/s -> HELD-CHECK
    -> not held: set down again gently, suction off, lift, STOP (never carry on with an empty gripper)
    -> held: straight up to the carry height at 20 mm/s -> carry (joint 1 turn) to above the place spot -> set_down()
       (60 mm/s to 30 mm above the seat, last 30 mm at 5 mm/s, suction off only when seated) -> lift.
Suction is never switched off in the air. If anything fails while a stone is held, the script stops and leaves
suction ON.

Held-check: the controller gives us no vacuum-OK input (only the valve output), so the check is a pluggable
function. --real asks the operator ("is the stone held? [y/N]"); the simulator looks at its scene; the fake
robot answers yes. Choose with --held-check ask|auto.

With --real the plan is printed first and one "y" starts the whole run (--confirm each: one per stone). A JSON log
of every run goes to data/runs/lay_row/.

--pick-from-camera: the stack changes between runs, so the wrist camera reads it before every stone (stack.py)
and that stone is picked; placing still follows the taught row. --scans FAR CLOSE rehearses it offline.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import POSITIONS, RUNS
from .robot import Pose, RobotError, connect

LOG_DIR = RUNS / "lay_row"
SET_DOWN_FROM = "paving.run.set_down"

FIRST_TOUCH_ABOVE_PRESSED = 17.0     # mm: a hanging block is seated when the tool is this far above the pressed height
SET_DOWN_SLOW_MM = 30.0
SET_DOWN_POSITION_TOL_MM = 2.0


def set_down(robot, x, y, touch_z, q, conf, *, slow_descent_mm=SET_DOWN_SLOW_MM,
             before_descent=None, before_release=None, slide=None):
    """Lower a held block to its seated height and release after any required checks.
    slide = (dx, dy, dz) in base mm: lower the block in the free space at (x+dx, y+dy) down to seat + dz, then move it
    diagonally into the slot (toward the corner of the laid neighbours) at 5 mm/s instead of straight down."""
    seat = touch_z + FIRST_TOUCH_ABOVE_PRESSED
    approach = seat + slow_descent_mm
    if slide is not None:
        dx, dy, dz = slide
        robot.move(Pose(x + dx, y + dy, max(approach, seat + dz + SET_DOWN_SLOW_MM), q, conf), speed=60, linear=True)
        robot.move(Pose(x + dx, y + dy, seat + dz, q, conf), speed=5, linear=True)       # down beside the slot
        robot.move(Pose(x, y, seat, q, conf), speed=5, linear=True)                      # diagonally into the corner
        actual = robot.pose()
        if not math.dist((actual.x, actual.y, actual.z), (x, y, seat)) <= SET_DOWN_POSITION_TOL_MM:
            raise RobotError("slide-in did not reach the seat")
        time.sleep(0.5)
        if before_release is not None:
            before_release()
        robot.vacuum(False)
        time.sleep(1.0)
        return

    def require_position(z, stage):
        actual = robot.pose()
        if not math.dist((actual.x, actual.y, actual.z), (x, y, z)) <= SET_DOWN_POSITION_TOL_MM:
            raise RobotError(f"set-down did not reach its {stage} position")

    if robot.pose().z > approach + SET_DOWN_POSITION_TOL_MM:
        robot.move(Pose(x, y, approach, q, conf), speed=60, linear=True)   # free air above the seat (30 until 29 Nov)
    if before_descent is not None:
        require_position(approach, "approach")
        before_descent()
        if slow_descent_mm > SET_DOWN_SLOW_MM:
            near_seat = seat + SET_DOWN_SLOW_MM
            robot.move(Pose(x, y, near_seat, q, conf), speed=5, linear=True)
            require_position(near_seat, "final approach")
    robot.move(Pose(x, y, seat, q, conf), speed=5, linear=True)
    time.sleep(0.5)
    if before_release is not None:
        require_position(seat, "seated")
        before_release()
    robot.vacuum(False)
    time.sleep(1.0)



STONE = (195.0, 95.0, 78.0)
LAST_REAL_BOX = {"x": (-1500.0, 1050.0), "y": (-1000.0, 800.0), "z": (-320.0, 950.0)}  # box used on the robot, 29 Nov


@dataclass
class Recipe:
    """Heights (mm) and speeds (mm/s). The pick and set-down numbers are the ones that worked on 28 Nov."""
    # 29 Nov 10:20 (Johan, demo): every speed about doubled
    hover: float = 50.0            # above the pressed height: down to here at approach_speed with an empty gripper
    approach_speed: float = 200.0  # free air, empty: 30 until 28 Nov, 60 until 29 Nov 07:20
    press_speed: float = 30.0
    press_last_mm: float = 6.0
    press_last_speed: float = 10.0
    settle_s: float = 2.5          # suction on -> wait -> lift
    lift_speed: float = 80.0       # every straight move up with a stone (20 until 29 Nov 07:20)
    check_lift: float = 40.0       # lift this far, then the held-check
    check_wait_s: float = 1.0
    carry_speed: float = 250.0     # carry WITH a stone (joint-1 turn; 100 until 29 Nov 07:20)
    carry_speed_empty: float = 400.0   # the way back with an empty gripper (200 until 29 Nov 07:20)
    empty_up_speed: float = 250.0  # straight up with an empty gripper (50 until 28 Nov, 100 until 29 Nov)
    retreat: float = 60.0          # lift after release, at lift_speed
    slide: tuple | None = None     # (dx, dy, dz) base mm: diagonal slide-in to the seat (see set_down); None = straight down


class NotHeld(RuntimeError):
    """The held-check said the gripper is empty: the run stops."""


class Stopped(RuntimeError):
    """The operator did not confirm."""


# ---------------------------------------------------------------- held-check (pluggable: fn(robot, info) -> bool)
def held_ask(robot, info) -> bool:
    """Operator answers with ONE key (y = held), earlier typing thrown away first. Anything but y = NOT held."""
    from .place_teach import held_key
    return held_key(robot, info)


def held_auto(robot, info) -> bool:
    """Simulator: is a block hanging on the gripper in the scene? Fake robot: always yes."""
    if hasattr(robot, "_load"):
        return any(b.get("held") for b in robot._load().get("blocks", []))
    return True


# ---------------------------------------------------------------- plan
def load_pose(store: dict, name: str) -> Pose:
    if name not in store:
        raise SystemExit(f"no position '{name}' in the positions file (have: {', '.join(store) or 'none'}); "
                         f"teach it with: python3 -s scripts/positions.py save {name}")
    s = store[name]
    return Pose(float(s["x"]), float(s["y"]), float(s["z"]), tuple(s["q"]), tuple(s["conf"]))


def grid_picks(anchor: Pose, size: str, col_xy, row_xy, col_pitch=98.0, row_pitch=198.0, skip: str = "",
               dz: float = 0.0) -> list:
    """Grab poses on the anchor's layer from the brick size alone (Johan's 28 Nov idea: fix one stone, the rest
    follows from 195 x 95 plus joints). Returns [(label 'c,r', Pose)] closest to the robot base first."""
    cols, rows = (int(v) for v in size.lower().split("x"))
    nc, nr = math.hypot(*col_xy), math.hypot(*row_xy)
    cx, cy, rx, ry = col_xy[0] / nc, col_xy[1] / nc, row_xy[0] / nr, row_xy[1] / nr
    left_out = {tuple(int(v) for v in c.split(",")) for c in skip.split(";") if c.strip()}
    cells = [(c, r) for c in range(cols) for r in range(rows) if (c, r) not in left_out]
    out = [(f"{c},{r}", anchor.moved(c * col_pitch * cx + r * row_pitch * rx, c * col_pitch * cy + r * row_pitch * ry, dz))
           for c, r in cells]
    return sorted(out, key=lambda lp: math.hypot(lp[1].x, lp[1].y))


def direction(base: Pose, toward: Pose | None = None, xy=None) -> tuple:
    """Unit vector in base x/y: from `base` toward a second taught pose, or the two numbers given."""
    dx, dy = (toward.x - base.x, toward.y - base.y) if toward is not None else (float(xy[0]), float(xy[1]))
    n = math.hypot(dx, dy)
    if n < (20.0 if toward is not None else 1e-9):
        raise SystemExit("direction too short: the second taught position must be at least 20 mm away in x/y")
    return (dx / n, dy / n)


def build_plan(pick: Pose, place: Pose, n: int, place_dir=(0.0, 0.0), pick_dir=(0.0, 0.0), place_pitch=200.0,
               pick_pitch=198.0, per_layer: int | None = None, layer_height=STONE[2], start_layer=0, start=0,
               carry_z: float | None = None, clear=150.0, places: list | None = None, picks: list | None = None) -> list:
    """One entry per stone: pick pose (pressed height), place pose (seated height), carry height.
    Stone i: stack column i % per_layer, stack layer start_layer + i // per_layer, row spot i, or places[i] when
    the seats are taught one by one (the paving plan's slots in laying order)."""
    per_layer = per_layer or n
    if places is not None and len(places) < n:
        raise SystemExit(f"{n} stones but only {len(places)} taught places")
    if picks is not None and len(picks) < n:
        raise SystemExit(f"{n} stones but only {len(picks)} grid picks")
    if n > 1 and place_dir == (0.0, 0.0) and places is None:
        raise SystemExit("more than one stone: give the row direction (--place-dir NAME or --place-dir-xy dx dy)")
    if min(n, per_layer) > 1 and pick_dir == (0.0, 0.0) and picks is None:
        raise SystemExit("more than one stone per stack layer: give --pick-dir NAME or --pick-dir-xy dx dy")
    if carry_z is None:  # clear of the stack top (first touch of the taught layer) and of the bed, whichever is higher
        carry_z = max([pick.z + FIRST_TOUCH_ABOVE_PRESSED, place.z] + [p.z for p in places or []]
                      + [p.z + FIRST_TOUCH_ABOVE_PRESSED for p in picks or []]) + clear
    plan = []
    for i in range(start, n):
        col, layer = i % per_layer, start_layer + i // per_layer
        pk = (picks[i] if picks is not None else
              pick.moved(col * pick_pitch * pick_dir[0], col * pick_pitch * pick_dir[1], -layer * layer_height))
        pl = places[i] if places is not None else place.moved(i * place_pitch * place_dir[0], i * place_pitch * place_dir[1])
        plan.append({"stone": i + 1, "column": col, "layer": layer, "pick": pk, "place": pl, "carry_z": carry_z})
    return plan


def check_plan(plan: list, box: dict | None, recipe: Recipe) -> list:
    """Problems that must stop the run before anything moves (empty list = fine)."""
    bad = []
    for t in plan:
        # a hanging stone's bottom is one stone height below its seat; + 10 mm (same rule as pick_tools.place_slide)
        top = max(t["pick"].z + FIRST_TOUCH_ABOVE_PRESSED, t["place"].z)
        if t["carry_z"] < top + STONE[2] + 10:
            bad.append(f"stone {t['stone']}: carry height {t['carry_z']:.0f} is less than a stone height + 10 mm "
                       f"above the seat ({top:.0f})")
        if t["carry_z"] < t["pick"].z + recipe.check_lift:
            bad.append(f"stone {t['stone']}: carry height below the held-check height")
        if box:
            for what, p, zs in (("pick", t["pick"], (t["pick"].z, t["carry_z"])),
                                ("place", t["place"], (t["place"].z, t["carry_z"]))):
                for ax, vals in (("x", (p.x,)), ("y", (p.y,)), ("z", zs)):
                    lo, hi = box[ax]
                    for v in vals:
                        if not lo <= v <= hi:
                            bad.append(f"stone {t['stone']}: {what} {ax} = {v:.0f} is outside the robot's "
                                       f"workspace box ({lo:g}..{hi:g})")
    return bad


def print_plan(plan: list, recipe: Recipe, out=print) -> None:
    out(f"{'stone':>5} {'layer':>5} {'col':>3} | {'pick x':>8} {'y':>8} {'pressed z':>9} | {'place x':>8} {'y':>8} "
        f"{'seat z':>8} | {'carry z':>7}")
    for t in plan:
        pk, pl = t["pick"], t["place"]
        out(f"{t['stone']:>5} {t['layer']:>5} {t['column']:>3} | {pk.x:8.1f} {pk.y:8.1f} {pk.z:9.1f} | {pl.x:8.1f} "
            f"{pl.y:8.1f} {pl.z:8.1f} | {t['carry_z']:7.1f}")
    out(f"pick: down {recipe.press_speed:g} mm/s, last {recipe.press_last_mm:g} mm at {recipe.press_last_speed:g} mm/s, "
        f"suction on, wait {recipe.settle_s:g} s, lift {recipe.lift_speed:g} mm/s, held-check {recipe.check_lift:g} mm up")
    out(f"place: set_down = {SET_DOWN_FROM} (60 mm/s to 30 mm above the seat, then 5 mm/s, suction off when seated), "
        f"lift {recipe.retreat:g} mm; carry: joint 1 turn at the carry height, {recipe.carry_speed:g} mm/s with a stone, "
        f"{recipe.carry_speed_empty:g} empty")


def workspace_box(robot) -> dict | None:
    """The box the robot will check targets against, or None if it cannot be read."""
    from .robot import fake
    if isinstance(robot, fake.FakeRobot):
        return dict(fake.LIMITS)
    if hasattr(robot, "_load"):
        from .robot import sim
        return dict(sim.BOX)
    try:
        v = {k: float(robot.read(k)) for k in ("lim_xmin", "lim_xmax", "lim_ymin", "lim_ymax", "lim_zmin", "lim_zmax")}
        return {a: (v[f"lim_{a}min"], v[f"lim_{a}max"]) for a in "xyz"}
    except Exception as e:  # noqa: BLE001
        print(f"could not read the workspace box from the robot ({e}); the robot itself still refuses targets outside it")
        return None


# ---------------------------------------------------------------- motion
def _at(p: Pose, z: float) -> Pose:
    return Pose(p.x, p.y, z, p.q, p.conf)


def go_above(robot, target: Pose, carry_z: float, recipe: Recipe, holding: bool, steps) -> None:
    """Between the pick side and the place side: straight up first, then carry at the carry height.

    Carry rule (Johan, 28 Nov): turn joint 1 only. So: move radially to the target's distance from the base,
    turn joint 1 by the angle between here and the target, then a short straight move onto the target (it also
    sets the taught orientation). This is the carry that worked with a stone on 28 Nov. A robot without
    turn_joint1 (the fake) or a turn beyond joint 1's range falls back to one joint move."""
    here = robot.pose()
    if here.z < carry_z - 1.0:
        steps("straight up to carry height", lambda: robot.move(
            _at(here, carry_z), speed=recipe.lift_speed if holding else recipe.empty_up_speed, linear=True))
    speed = recipe.carry_speed if holding else recipe.carry_speed_empty
    here = robot.pose()
    r_here, r_target = math.hypot(here.x, here.y), math.hypot(target.x, target.y)
    if hasattr(robot, "turn_joint1") and hasattr(robot, "joints") and r_here > 100 and r_target > 100:
        turn = math.degrees(math.atan2(target.y, target.x) - math.atan2(here.y, here.x))
        turn = (turn + 180.0) % 360.0 - 180.0
        if -260.0 <= robot.joints()[0] + turn <= 260.0:
            k = r_target / r_here
            if abs(r_target - r_here) > 5.0:
                steps("carry: in or out to the target's radius", lambda: robot.move(
                    Pose(here.x * k, here.y * k, carry_z, here.q, here.conf), speed=min(speed, 60.0), linear=True))
            if abs(turn) > 0.5:
                steps(f"carry: joint 1 turn {turn:+.0f} deg", lambda: robot.turn_joint1(turn, speed=speed))
            steps("carry: onto the spot at carry height", lambda: robot.move(_at(target, carry_z), speed=min(speed, 60.0), linear=True))
            return
    steps("joint move at carry height", lambda: robot.move(_at(target, carry_z), speed=speed, linear=False))


def lay_stone(robot, t: dict, recipe: Recipe, held_check, rec: dict, status: dict, sleep=None,
              *, confirm=None, prepare_placement=None, verify_descent=None, place_held=None) -> None:
    """One stone: pick, held-check, carry, set down. Raises NotHeld (after putting the gripper back down and
    switching suction off there) if the check fails. status["holding"] tells the caller whether suction is on
    with (possibly) a stone, e.g. after a RobotError."""
    pk, pl, carry_z = t["pick"], t["place"], t["carry_z"]
    sleep = sleep or time.sleep
    slow_descent = t.get("guarded_descent_mm")
    if slow_descent is not None and confirm is None:
        raise Stopped("guarded placement requires an operator to confirm descent and seating")

    def steps(name, fn):
        t0 = time.time()
        fn()
        rec["steps"].append({"step": name, "s": round(time.time() - t0, 2)})

    def check_placement(key, question):
        try:
            rec[key] = bool(confirm(f"stone {t['stone']}: {question} [y/N] "))
        except EOFError:
            rec[key] = False
        if not rec[key]:
            raise Stopped(f"stone {t['stone']}: {key.replace('_', ' ')} not confirmed")

    def confirm_descent():
        if verify_descent is not None:
            verify_descent(pl)
        check_placement("descent", "Brick level and aligned over a clear slot? Lower?")

    go_above(robot, pk, carry_z, recipe, False, steps)
    steps("suction off (gripper empty, before going down)", lambda: robot.vacuum(False))
    steps("down to hover", lambda: robot.move(_at(pk, pk.z + recipe.hover), speed=recipe.approach_speed, linear=True))
    steps("down to 6 mm above pressed height", lambda: robot.move(
        _at(pk, pk.z + recipe.press_last_mm), speed=recipe.press_speed, linear=True))
    steps("press to pressed height", lambda: robot.move(pk, speed=recipe.press_last_speed, linear=True))
    status["holding"] = True                       # from here suction may be on: never switch it off in the air
    steps("suction on", lambda: robot.vacuum(True))
    sleep(recipe.settle_s)
    steps("lift for the held-check", lambda: robot.move(
        _at(pk, pk.z + recipe.check_lift), speed=recipe.lift_speed, linear=True))
    sleep(recipe.check_wait_s)
    held = bool(held_check(robot, {"stone": t["stone"], "pick": pk, "tool_z": pk.z + recipe.check_lift}))
    rec["held_check"] = {"held": held, "by": getattr(held_check, "__name__", str(held_check)),
                         "time": time.strftime("%H:%M:%S"), "tool_z": round(pk.z + recipe.check_lift, 1)}
    if not held:
        # the check may be wrong: go down first, switch off only there (28 Nov: a wrong check dropped a block)
        steps("NOT held: back down at the pick spot, suction off", lambda: set_down(robot, pk.x, pk.y, pk.z, pk.q, pk.conf))
        status["holding"] = False
        steps("lift (empty)", lambda: robot.move(_at(pk, pk.z + recipe.hover), speed=recipe.lift_speed, linear=True))
        raise NotHeld(f"stone {t['stone']} not held after the lift")
    go_above(robot, pl, carry_z, recipe, True, steps)
    if prepare_placement is not None:
        pl = prepare_placement(pl)
    checks = {}
    if slow_descent is not None:
        rec["guarded_descent_mm"] = slow_descent
        checks = {
            "slow_descent_mm": slow_descent,
            "before_descent": confirm_descent,
            "before_release": lambda: check_placement(
                "seating", "Brick resting flat on the bedding and clear of neighbours? Release suction?"),
        }
    # set_down takes the pressed height of a pick and stops 17 mm above it = our taught seated height
    slide = t.get("slide", recipe.slide)
    if slide is not None:
        rec["slide_in"] = list(slide)
    placed = {}
    steps("set down and release", lambda: placed.update(result=(place_held or set_down)(
        robot, pl.x, pl.y, pl.z - FIRST_TOUCH_ABOVE_PRESSED, pl.q, pl.conf, slide=slide, **checks)))
    status["holding"] = False
    if placed.get("result") == "skipped":      # the placer put the stone back on the pile: the arm is not at the slot
        rec["skipped"] = True
        return
    steps("lift after release", lambda: robot.move(_at(pl, pl.z + recipe.retreat), speed=recipe.lift_speed, linear=True))


def _pose_dict(p: Pose) -> dict:
    return {"x": round(p.x, 2), "y": round(p.y, 2), "z": round(p.z, 2), "q": list(p.q), "conf": list(p.conf)}


def run(robot, plan: list, recipe: Recipe = Recipe(), held_check=held_auto, confirm=None, log_path: Path | None = None,
        meta: dict | None = None, sleep=None, out=print, pick_provider=None, box: dict | None = None,
        *, raise_after: bool = True, prepare_placement=None, verify_descent=None, place_held=None) -> dict:
    """Lays the stones of `plan`. confirm(text) -> bool is asked before every stone and at guarded placement checks.
    pick_provider(robot, t) -> Pose or None replaces the planned pick pose of each stone just before it is
    picked (the camera reading the stack: see stack.py); None stops the run. Its pose is checked against `box`.
    prepare_placement(seat) can inspect the held stone at clearance and return the actual set-down pose.
    verify_descent(seat) runs at the guarded approach before lowering.
    place_held can replace the default set-down motion with another guarded path.
    With raise_after=False the final release ends at the normal retreat height.
    Returns the log (also written to log_path after every stone). log["result"]: "done", "not held",
    "stopped by operator", "robot error" or "interrupted"."""
    log = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "meta": meta or {}, "recipe": asdict(recipe),
           "set_down": f"{place_held.__module__}.{place_held.__name__}" if place_held else SET_DOWN_FROM,
           "plan": [{**{k: t[k] for k in ("stone", "column", "layer", "carry_z")}, "pick": _pose_dict(t["pick"]),
                     "place": _pose_dict(t["place"])} for t in plan],
           "stones": [], "result": "running"}
    status = {"holding": False}

    def save():
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(json.dumps(log, indent=1))

    t_run = time.time()
    try:
        for t in plan:
            pk, pl = t["pick"], t["place"]
            text = (f"stone {t['stone']}: pick ({pk.x:.0f}, {pk.y:.0f}, {pk.z:.0f}) layer {t['layer']} -> "
                    f"place ({pl.x:.0f}, {pl.y:.0f}, {pl.z:.0f})")
            if confirm is not None and not confirm(text + ". Gripper empty, path free? Start? [y/N] "):
                raise Stopped(f"not confirmed before stone {t['stone']}")
            out(text)
            rec = {"stone": t["stone"], "started": time.strftime("%H:%M:%S"), "steps": [], "held_check": None,
                   "result": "running"}
            log["stones"].append(rec)
            if pick_provider is not None:
                found = pick_provider(robot, t)
                if found is None:
                    rec["result"] = "no pickable stone found"
                    raise Stopped(f"the camera found no pickable stone for stone {t['stone']}")
                # a stone on a higher layer than the taught pick needs a higher carry (same 150 mm clearance)
                t = {**t, "pick": found, "carry_z": max(t["carry_z"], found.z + FIRST_TOUCH_ABOVE_PRESSED + 150.0)}
                bad = check_plan([t], box, recipe)
                if bad:
                    rec["result"] = "camera pick refused"
                    raise Stopped("camera pick refused: " + "; ".join(bad))
                rec["pick_from_camera"] = _pose_dict(found)
                out(f"stone {t['stone']}: camera pick at ({found.x:.0f}, {found.y:.0f}, {found.z:.0f})")
            t0 = time.time()
            try:
                lay_stone(robot, t, recipe, held_check, rec, status, sleep, confirm=confirm,
                          prepare_placement=prepare_placement, verify_descent=verify_descent, place_held=place_held)
                rec["result"] = "skipped" if rec.get("skipped") else "placed"
            except BaseException as e:
                rec["result"] = f"{type(e).__name__}: {e}"
                raise
            finally:
                rec["s"] = round(time.time() - t0, 1)
                save()
            out(f"stone {t['stone']} {rec['result']} in {rec['s']:.0f} s")
        if plan and raise_after:  # leave the row: straight up, empty
            here = robot.pose()
            if here.z < plan[-1]["carry_z"] - 1.0:
                robot.move(_at(here, plan[-1]["carry_z"]), speed=recipe.empty_up_speed, linear=True)
        log["result"] = "done"
    except NotHeld as e:
        log["result"], log["error"] = "not held", str(e)
        out(f"STOP: {e}. The gripper was put back down and suction is off. Nothing was carried.")
    except Stopped as e:
        log["result"], log["error"] = "stopped by operator", str(e)
        out(f"stopped: {e}")
    except RobotError as e:
        log["result"], log["error"] = "robot error", str(e)
        out(f"STOP, robot refused or stopped: {e}")
    except KeyboardInterrupt:
        log["result"], log["error"] = "interrupted", "Ctrl-C"
        out("interrupted")
    if status["holding"]:
        log["suction_left_on"] = True
        out("!! SUCTION IS STILL ON and a stone may hang on the gripper. Do NOT switch it off in the air: "
            "support the stone or lower it onto a surface first.")
    log["placed"] = sum(1 for s in log["stones"] if s["result"] == "placed")
    log["s"] = round(time.time() - t_run, 1)
    save()
    return log


# ---------------------------------------------------------------- command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Lay a straight row of stones from taught positions (no camera).")
    ap.add_argument("pick", help="positions.json name: tool pose PRESSED on the first stack stone (top layer)")
    ap.add_argument("place", help="positions.json name: tool pose with the stone SEATED at the first row spot")
    ap.add_argument("-n", "--stones", type=int, default=1)
    ap.add_argument("--slide", nargs=3, type=float, metavar=("DX", "DY", "DZ"),
                    help="diagonal set-down: lower the stone at seat + (DX, DY) base mm down to DZ above the seat in free "
                         "space, then slide it diagonally into the slot; learn the numbers from a hand demonstration with "
                         "scripts/paving.py learn-slide")
    ap.add_argument("--placer", choices=["straight", "run5", "mixed"], default="straight",
                    help="set-down: straight = down onto the taught seat (or --slide); run5 = Dongyoon's slide-in "
                         "(stage 25 mm out on the open sides, lower to 40 mm above the bedding, slide, lower; asks the "
                         "operator before each step and before release; run5_demo.place_paver); mixed = run5 diagonal "
                         "for the slots in --open-sides, straight down for the others, untaught slots predicted from the "
                         "bed fit, and a failed set-down is taught by hand and saved (place_teach.py)")
    ap.add_argument("--open-sides", default="",
                    help="run5 placer: open sides per slot, e.g. '158:1,0;146:1,-1' (+1/-1 along the slot's x/y axis); "
                         "158, 157 and 147 are known from run5_demo.SLOTS")
    ap.add_argument("--learn-place", action="store_true",
                    help="with --place-list and --real: wrist photo + depth above every taught slot before the set-down "
                         "and after the release, saved with the slot (learn_place.py fit teaches the camera from them)")
    ap.add_argument("--place-list", help="comma-separated positions.json names, one seat per stone in this order "
                                         "(the paving plan's taught slots, e.g. plan_137,plan_143,...); PLACE is then "
                                         "only a label")
    ap.add_argument("--pick-grid", metavar="COLSxROWS",
                    help="grid picks, no camera: PICK is the hand-set anchor grab (e.g. stack_anchor) and the other stones "
                         "of its layer follow from the brick size; COLS side by side, ROWS along the long side; taken "
                         "closest to the robot first")
    ap.add_argument("--grid-col-xy", nargs=2, type=float, default=(-1.0, 0.0), metavar=("DX", "DY"),
                    help="grid: base direction from the anchor to the stone beside it (default -x, away from the robot)")
    ap.add_argument("--grid-row-xy", nargs=2, type=float, default=(0.0, -1.0), metavar=("DX", "DY"),
                    help="grid: base direction to the next stone along the long side (default -y)")
    ap.add_argument("--grid-col-pitch", type=float, default=98.0, help="grid: mm per stone side by side (95 + joint)")
    ap.add_argument("--grid-row-pitch", type=float, default=198.0, help="grid: mm per stone along (195 + joint)")
    ap.add_argument("--grid-skip", default="", help="grid: cells to leave out, e.g. '1,0;2,1' (col,row from the anchor 0,0)")
    ap.add_argument("--place-dir", help="positions.json name: the row runs from PLACE toward this pose (x/y only)")
    ap.add_argument("--place-dir-xy", nargs=2, type=float, metavar=("DX", "DY"), help="row direction in base x/y")
    ap.add_argument("--place-pitch", type=float, default=200.0, help="mm between row spots (default 200 = 195 + 5)")
    ap.add_argument("--pick-dir", help="positions.json name: the stack row runs from PICK toward this pose")
    ap.add_argument("--pick-dir-xy", nargs=2, type=float, metavar=("DX", "DY"), help="stack row direction in base x/y")
    ap.add_argument("--pick-pitch", type=float, default=198.0, help="mm between stack stones (default 198)")
    ap.add_argument("--per-layer", type=int, help="stones taken from one stack layer before going one layer lower "
                                                  "(default: all from the same layer)")
    ap.add_argument("--start-layer", type=int, default=0, help="0 = the taught layer, 1 = one layer (78 mm) lower, ...")
    ap.add_argument("--layer-height", type=float, default=STONE[2])
    ap.add_argument("--start", type=int, default=0, help="skip the first N stones (continue a stopped row)")
    ap.add_argument("--pick-z-offset", type=float, default=0.0, help="added to the taught pick z (taught at first touch: -17)")
    ap.add_argument("--place-z-offset", type=float, default=0.0, help="added to the taught place z")
    ap.add_argument("--carry-z", type=float, help="tool z for the carry (default: higher of stack top / seat + --clear)")
    ap.add_argument("--clear", type=float, default=150.0, help="default carry height above the higher side, mm")
    ap.add_argument("--carry-speed", type=float, default=Recipe.carry_speed, help="carry speed WITH a stone")
    ap.add_argument("--confirm", choices=["once", "each", "none"], default="once",
                    help="with --real: ask once before the run (default), before every stone, or never (none: the "
                         "operator watches with the stop button)")
    ap.add_argument("--pick-from-camera", action="store_true",
                    help="read the stack with the wrist camera before every stone and pick the stone it finds "
                         "(the taught PICK pose then only gives the carry height). Needs --real, or --scans")
    ap.add_argument("--scans", nargs=2, type=Path, metavar=("FAR", "CLOSE"),
                    help="saved scans to use in place of the camera (offline rehearsal of --pick-from-camera)")
    ap.add_argument("--stone-near", nargs=2, type=float, metavar=("X", "Y"), help="camera pick: prefer the stone nearest to this")
    ap.add_argument("--picker", choices=["outline", "depth-first", "dino"], default="outline",
                    help="camera pick: outline = 28 Nov stack reader; depth-first = run3's picker (pick3.py, needs the "
                         "model environment), closest stone to the robot first")
    ap.add_argument("--scan-pose", default="pile_view", help="depth-first: taught pose for the pile overview")
    ap.add_argument("--look-at", nargs=2, type=float, metavar=("X", "Y"),
                    help="depth-first: aim the close look at this base x y (mm) instead of the overview's choice")
    ap.add_argument("--positions", type=Path, default=POSITIONS, help="positions file (default positions.json)")
    ap.add_argument("--real", action="store_true", help="the robot in .env; prints the plan and asks before it starts")
    ap.add_argument("--sim", action="store_true", help="the simulated GoFa (paving/robot/sim.py)")
    ap.add_argument("--held-check", choices=["ask", "auto"], help="default: ask with --real, auto otherwise")
    ap.add_argument("--dry-run", action="store_true", help="print the plan only")
    a = ap.parse_args(argv)
    if a.real and a.sim:
        ap.error("--real or --sim, not both")

    store = json.loads(a.positions.read_text()) if a.positions.exists() else {}
    pick = load_pose(store, a.pick).moved(dz=a.pick_z_offset)
    # mixed placer: PLACE is only a label when it is not taught (the seats come from --place-list)
    place = (load_pose(store, a.place).moved(dz=a.place_z_offset) if a.placer != "mixed" or a.place in store else None)
    place_dir = (direction(place, toward=load_pose(store, a.place_dir)) if a.place_dir else
                 direction(place, xy=a.place_dir_xy) if a.place_dir_xy else (0.0, 0.0))
    pick_dir = (direction(pick, toward=load_pose(store, a.pick_dir)) if a.pick_dir else
                direction(pick, xy=a.pick_dir_xy) if a.pick_dir_xy else (0.0, 0.0))
    if a.pick_from_camera:
        if pick_dir == (0.0, 0.0):
            pick_dir = (0.0, 1.0)   # not used: the camera chooses every pick
        # the taught pick only gives the carry height: keep it in place for every stone. With the 198 mm stack pitch the
        # placeholder left the workspace box from the sixth stone on and the whole plan was refused (found 29 Nov).
        a.pick_pitch = 0.0
    recipe = Recipe(carry_speed=a.carry_speed, slide=tuple(a.slide) if a.slide else None)
    seats = None
    if a.placer == "mixed":
        if not a.place_list:
            ap.error("--placer mixed needs --place-list")
        if a.learn_place:
            ap.error("--placer mixed and --learn-place both replace the set-down: use one")
        from .place_teach import Seats
        seats = Seats(a.positions)
        places = [seats.pose(n.strip()).moved(dz=a.place_z_offset) for n in a.place_list.split(",") if n.strip()]
        place = place or places[0]
        print("seats: " + ", ".join(f"{n.strip()} {'taught' if seats.taught(n.strip()) else 'predicted'}"
                                     for n in a.place_list.split(",") if n.strip()))
    else:
        places = ([load_pose(store, n.strip()).moved(dz=a.place_z_offset) for n in a.place_list.split(",") if n.strip()]
                  if a.place_list else None)
    picks = None
    if a.pick_grid:
        if a.pick_from_camera:
            ap.error("--pick-grid or --pick-from-camera, not both")
        picks = grid_picks(pick, a.pick_grid, a.grid_col_xy, a.grid_row_xy, a.grid_col_pitch, a.grid_row_pitch,
                           a.grid_skip, -a.start_layer * a.layer_height)
        print("grid picks, closest to the robot first: " + ", ".join(f"{lab} ({p.x:.0f}, {p.y:.0f})" for lab, p in picks))
        picks = [p for _, p in picks]
        if pick_dir == (0.0, 0.0):
            pick_dir = (0.0, 1.0)   # not used: the grid gives every pick
    plan = build_plan(pick, place, a.stones, place_dir, pick_dir, a.place_pitch, a.pick_pitch, a.per_layer,
                      a.layer_height, a.start_layer, a.start, a.carry_z, a.clear, places, picks)

    kind = "real" if a.real else "sim" if a.sim else "fake"
    print(f"robot: {kind} | pick '{a.pick}', place '{a.place}' | row direction ({place_dir[0]:+.3f}, {place_dir[1]:+.3f}) "
          f"pitch {a.place_pitch:g} | stack direction ({pick_dir[0]:+.3f}, {pick_dir[1]:+.3f}) pitch {a.pick_pitch:g}")
    print_plan(plan, recipe)
    if a.dry_run:
        bad = check_plan(plan, LAST_REAL_BOX, recipe)
        print("\n".join(["PROBLEMS (box = the one last used on the robot, 28 Nov):"] + bad) if bad else
              "dry run: plan is inside the box last used on the robot (28 Nov); nothing moved")
        return 1 if bad else 0

    if kind == "fake":  # the fake's box is the module default (z >= 50); the real one was widened for the stack
        from .robot import fake
        fake.LIMITS.update(LAST_REAL_BOX)
    robot = connect(fake=(kind == "fake"), sim=True if kind == "sim" else False)
    try:
        if a.placer == "mixed":     # a slot the robot's box does not allow is left out; the others are still laid
            box0, kept = workspace_box(robot), []
            for t in plan:
                problems = check_plan([t], box0, recipe)
                if problems:
                    print(f"LEFT OUT, not laid: " + "; ".join(problems))
                else:
                    kept.append(t)
            if not kept:
                print("PLAN REFUSED, nothing moved: no slot is inside the robot's workspace box")
                return 1
            plan = kept
        bad = check_plan(plan, workspace_box(robot), recipe)
        if bad:
            print("\n".join(["PLAN REFUSED, nothing moved:"] + bad))
            return 1
        st = robot.state()
        if not st.ready_to_move:
            print(f"robot not ready: {st.ctrl_state}, mode {st.op_mode}, RAPID running={st.rapid_running}")
            return 1
        held_check = held_ask if (a.held_check or ("ask" if a.real else "auto")) == "ask" else held_auto
        ask = lambda text: input(text).strip().lower() == "y"  # noqa: E731
        confirm = ask if (a.real and a.confirm == "each") else None
        box = workspace_box(robot)
        pick_provider = None
        if a.pick_from_camera:
            from . import stack
            if a.picker in ("depth-first", "dino"):
                from . import pick3
                det = pick3.detector(a.picker)
                if a.scans:
                    far, close = stack.load_scan(a.scans[0]), stack.load_scan(a.scans[1])

                    def pick_provider(_robot, _t):
                        return pick3.offline_pick(far, close, store, det=det)
                elif a.real:
                    def pick_provider(rb, t):
                        save = RUNS / "pick3" / f"{time.strftime('%Y%m%d-%H%M%S')}_stone{t['stone']}"
                        save.mkdir(parents=True, exist_ok=True)
                        return pick3.camera_pick(rb, store, save, det=det, scan_pose=a.scan_pose, box=box,
                                                 look_at=a.look_at)[0]
                else:
                    print("--pick-from-camera needs --real (camera at the robot) or --scans FAR CLOSE")
                    return 1
            elif a.scans:
                far, close = stack.load_scan(a.scans[0]), stack.load_scan(a.scans[1])
                ref = load_pose(store, stack.site()["ref_pose"])

                def pick_provider(_robot, _t):
                    st, _ = stack.find_stone(far, lambda c: close, stack.site(), a.stone_near)
                    return stack.pick_pose(st, ref, stack.site()) if st else None
            elif a.real:
                def pick_provider(rb, t):
                    save = RUNS / "stack" / f"{time.strftime('%Y%m%d-%H%M%S')}_stone{t['stone']}"
                    return stack.camera_pick(rb, store=store, near=a.stone_near, save_dir=save)[0]
            else:
                print("--pick-from-camera needs --real (camera at the robot) or --scans FAR CLOSE")
                return 1
        if a.real and a.confirm == "once" and plan and not ask(
                f"{len(plan)} stones as printed above. Gripper empty, area clear, someone at the stop button? Start? [y/N] "):
            print("stopped: not confirmed")
            return 2
        here = robot.pose()
        print(f"tool now at ({here.x:.0f}, {here.y:.0f}, {here.z:.0f}); first move: straight up to z "
              f"{plan[0]['carry_z']:.0f}, then the carry (joint 1 turn) to above the pick spot" if plan else "nothing to do")
        log_path = LOG_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{kind}.json"
        hooks = {}
        last_pick = {}
        if pick_provider is not None:           # remember where the held stone came from: a skipped slot returns it
            provider = pick_provider

            def pick_provider(rb, t):
                last_pick["pose"] = provider(rb, t)
                return last_pick["pose"]
        if a.placer == "run5":
            if not a.place_list:
                print("--placer run5 needs --place-list (taught slots)"); return 1
            from . import run5_demo
            sides = dict(run5_demo.SLOTS)
            for item in (s for s in a.open_sides.split(";") if s.strip()):
                k, v = item.split(":")
                sides[int(k)] = tuple(int(float(c)) for c in v.split(","))
            names = [n.strip() for n in a.place_list.split(",") if n.strip()]
            slides = {}
            for i, n in enumerate(names):
                order = int(n.split("_")[-1])
                if order not in sides:
                    print(f"--placer run5: open sides of {n} unknown, give them with --open-sides {order}:SX,SY"); return 1
                slides[i] = (*run5_demo.stage_offset(plan[i]["place"], sides[order]), run5_demo.ABOVE_BEDDING_MM)
            ask_op = lambda text: input(text + " [y/N] ").strip().lower() == "y"  # noqa: E731
            done = {"i": 0}

            def run5_set_down(rb, x, y, touch_z, q, conf, **_kw):
                seat = Pose(x, y, touch_z + FIRST_TOUCH_ABOVE_PRESSED, q, conf)
                run5_demo.place_paver(rb, seat, slides[done["i"]], box, ask_op, record=lambda *a, **k: None)
                done["i"] += 1
            hooks = dict(place_held=run5_set_down)
            print("placer run5: slides " + ", ".join(f"{names[i]} {tuple(round(v) for v in s)}" for i, s in slides.items()))
        if a.placer == "mixed":
            from . import place_teach
            sides = {}
            for item in (s for s in a.open_sides.split(";") if s.strip()):
                k, v = item.split(":")
                sides[int(k)] = tuple(int(float(c)) for c in v.split(","))
            names = [n.strip() for n in a.place_list.split(",") if n.strip()]
            events = []
            # --confirm none: run5's step questions answered yes (Johan: "put it down by yourself, we only intervene
            # when you are wrong"); a failed set-down still stops and asks for the hand seat
            auto = (lambda text: (print(text, "-> yes"), True)[1]) if a.confirm == "none" else place_teach.ask_key
            planned_pick = {(round(t["place"].x, 1), round(t["place"].y, 1)): t["pick"] for t in plan}
            hooks = dict(place_held=place_teach.make_placer(
                box, names, places, seats, sides, ask=auto, events=events, recipe=recipe,
                last_pick=lambda x, y: last_pick.get("pose") or planned_pick.get((round(x, 1), round(y, 1))),
                auto_skip=a.confirm == "none"))
            print("placer mixed: " + ", ".join(f"{n} {'diagonal ' + str(sides[place_teach.slot_number(n)]) if place_teach.slot_number(n) in sides else 'straight down'}"
                                               for n in names[a.start:a.start + a.stones]))
        if a.learn_place:
            if not a.place_list:
                print("--learn-place needs --place-list (the taught slots are the truth)"); return 1
            from . import learn_place
            hk, prepare, place_held = learn_place.capture_hooks([n.strip() for n in a.place_list.split(",")], store)
            hk["robot"] = robot
            hooks = dict(prepare_placement=prepare, place_held=place_held)
            print(f"learn-place: photos go to {hk['session']}")
        log = run(robot, plan, recipe, held_check, confirm, log_path,
                  meta={"robot": kind, "args": {k: str(v) for k, v in vars(a).items()}},
                  pick_provider=pick_provider, box=box, **hooks)
        if a.placer == "mixed" and events:     # how every slot went: seated by itself or taught by hand (+ shift)
            log["placing"] = events
            log_path.write_text(json.dumps(log, indent=1, default=str))
            for ev in events:
                print(f"  {ev['slot']}: " + (f"skipped, stone back on the pile ({ev['why'][:60]})" if ev.get("skipped")
                                            else f"taught by hand, {ev['shift_mm']} mm off" if ev.get("taught_by_hand")
                                            else f"{ev['how']}, pressed to the limit {ev['above_mm']} mm above the seat"
                                            if ev.get("at_limit") else f"{ev['how']}, seated by itself"))
        skipped = sum(1 for s in log["stones"] if s["result"] == "skipped")
        print(f"{log['placed']} of {len(plan)} stones placed" + (f", {skipped} skipped" if skipped else "")
              + f", result: {log['result']}; log {log_path}")
        return 0 if log["result"] == "done" else 2
    finally:
        robot.close()


if __name__ == "__main__":
    sys.exit(main())


def learn_slide(demo_dir, before_mm: float = 40.0) -> tuple:
    """Slide-in offset (dx, dy, dz) from a recorded hand-guided insertion (rec_motion: poses.jsonl): the seat is the last
    pose before the suction went off; the start of the slide is the last pose, going back in time, that is still within
    BEFORE_MM of the seat. Returns that start minus the seat, in base mm."""
    rows = [json.loads(line) for line in Path(demo_dir, "poses.jsonl").read_text().splitlines() if line.strip()]
    off = next((i for i in range(1, len(rows)) if rows[i - 1]["suction_on"] and not rows[i]["suction_on"]), None)
    if off is None:
        raise SystemExit("no suction release in this recording")
    seat = rows[off - 1]
    start = seat
    for r in reversed(rows[:off]):
        if math.dist((r["x"], r["y"], r["z"]), (seat["x"], seat["y"], seat["z"])) > before_mm:
            break
        start = r
    return (round(start["x"] - seat["x"], 1), round(start["y"] - seat["y"], 1), round(start["z"] - seat["z"], 1))
