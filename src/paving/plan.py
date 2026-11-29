"""Lay stones from Vlad's paving plan: plan millimetres -> robot targets -> the same laying sequence as lay_row.py.

Step 1, once per robot/bed position: tell the adapter where the bed lies in the robot's frame. Seat a held stone
exactly on two plan spots (far apart, same plan angle), save each tool pose with positions.py, then:

    python3 scripts/paving.py plan calibrate ref_a 1 ref_b 12          poses ref_a / ref_b sit on plan stones 1 and 12

    one pose only, if the bed direction is known (plan +x in robot base x/y):
    python3 scripts/paving.py plan calibrate ref_a 1 --plan-x-xy 0 1

This writes calibration/bed_in_base.json (x0, y0, yaw_deg, seat_z, the reference tool orientation). Because the
poses are taught with a stone on the gripper, the grip offset between tool and stone centre is included.

Step 2, lay:

    python3 scripts/paving.py plan lay row_pick --orders 13-15 --pick-dir-xy 0 -1 --dry-run     plan only
    python3 scripts/paving.py plan lay row_pick --orders 13-15 --pick-dir-xy 0 -1               fake robot
    python3 scripts/paving.py plan lay row_pick --orders 13-15 --pick-dir-xy 0 -1 --sim         simulator
    python3 scripts/paving.py plan lay row_pick --orders 13-15 --pick-dir-xy 0 -1 --real        asks before every stone
    python3 scripts/paving.py plan lay row_pick --bed-observation path/to/bed-result.json --dry-run

    python3 scripts/paving.py plan list --orders 1-20       show plan stones and their robot targets, moves nothing

--orders are the plan's laying_order numbers ("13-15", "13,14,20"). Stones marked cut or skip, and square stones,
are left out (a note says which). The pick side works as in lay_row.py: ROW_PICK is the tool pose pressed on the
first stack stone, the i-th stone comes from the next stack spot.

Not checked on the real robot (29 Nov): everything. A plan stone turned by 90 deg gets the tool turned by 90 deg
about the vertical; whether the arm reaches that without a wrist flip has to be seen on the robot at low speed.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

from . import run as lay_row
from .config import BED, PLAN, POSITIONS, RUNS
from .robot import Pose, connect
from .run import LAST_REAL_BOX, Recipe, check_plan, load_pose, print_plan, run

LOG_DIR = RUNS / "lay_plan"
REAL_BED_MM = 2435.0


# ---- plan
def load_plan(path: Path) -> dict:
    plan = json.loads(path.read_text())
    plan["by_order"] = {int(s["laying_order"]): s for s in plan["stones"]}
    return plan


def parse_orders(text: str) -> list:
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def select(plan: dict, orders: list, squares=False) -> tuple:
    """Stones to lay in the order given, and notes about the ones left out."""
    stones, notes = [], []
    for o in orders:
        s = plan["by_order"].get(o)
        if s is None:
            notes.append(f"order {o}: not in the plan")
        elif s.get("ellipse_status", "lay") != "lay":
            notes.append(f"order {o}: marked '{s['ellipse_status']}' (manhole), left out")
        elif s["type"] != "rectangular" and not squares:
            notes.append(f"order {o}: {s['type']} stone, left out (the pick side only knows 195 x 95 stones)")
        else:
            stones.append(s)
    return stones, notes


def grid_bounds(stone: dict) -> tuple:
    x, y, width, height = (stone[key] for key in ("cx0", "cy0", "wc", "hc"))
    if any(type(value) is not int for value in (x, y, width, height)) or min(width, height) < 1:
        raise ValueError("Local selection requires integer plan grid footprints with positive dimensions.")
    return x, y, x + width, y + height


def share_edge(first: tuple, second: tuple) -> bool:
    ax0, ay0, ax1, ay1 = first
    bx0, by0, bx1, by1 = second
    return (
        (ax1 == bx0 or bx1 == ax0) and max(ay0, by0) < min(ay1, by1)
    ) or (
        (ay1 == by0 or by1 == ay0) and max(ax0, bx0) < min(ax1, bx1)
    )


def local_candidates(plan: dict, observation: dict, squares=False) -> list:
    """Find observed empty slots sharing an edge with an observed laid stone."""
    bed = observation.get("bed", observation)
    if bed.get("frame") != "vlad_bed_mm":
        raise ValueError("The bed observation must use the vlad_bed_mm plan frame.")
    if bed.get("layout_check", {}).get("state") == "mismatch":
        raise ValueError("The observed laid stones disagree with the plan. Register a matching bed image first.")

    seen = set()
    empty, filled = [], []
    for slot in bed["slots"]:
        order = slot["laying_order"]
        if order in seen:
            raise ValueError(f"Duplicate stone order {order} in the bed observation.")
        seen.add(order)
        state = slot["state"]
        if state in ("unknown", "excluded"):
            continue
        if state not in ("empty", "filled"):
            raise ValueError(f"Unknown observation state for order {order}: {state!r}.")
        stone = plan["by_order"].get(order)
        if stone is None or any(slot[key] != stone[key] for key in ("type", "x_mm", "y_mm", "angle_deg")):
            raise ValueError(f"Observed order {order} does not match the selected plan. Regenerate the observation.")
        if stone.get("ellipse_status", "lay") != "lay":
            continue
        if state == "filled":
            filled.append(grid_bounds(stone))
        elif stone["type"] == "rectangular" or squares:
            empty.append((stone, grid_bounds(stone)))

    return sorted(
        (stone for stone, bounds in empty if any(share_edge(bounds, anchor) for anchor in filled)),
        key=lambda stone: stone["laying_order"],
    )


# ---- bed in the robot base frame
def rot_z(q, deg):
    """Quaternion (w, x, y, z) turned by deg about the base z axis."""
    h = math.radians(deg) / 2
    w2, z2 = math.cos(h), math.sin(h)
    w, x, y, z = q
    return (w2 * w - z2 * z, w2 * x - z2 * y, w2 * y + z2 * x, w2 * z + z2 * w)


def calibrate(stone_a: dict, pose_a: Pose, stone_b: dict | None = None, pose_b: Pose | None = None,
              plan_x_xy=None, handed=1) -> dict:
    """Bed frame from one or two taught poses that sit on known plan stones.
    base = (x0, y0) + R(yaw) * (plan x, handed * plan y); handed = -1 if the plan is a mirror image of the bed."""
    ax, ay = stone_a["x_mm"], handed * stone_a["y_mm"]
    if stone_b is not None:
        if stone_a["angle_deg"] != stone_b["angle_deg"]:
            raise SystemExit("the two reference stones must have the same plan angle")
        bx, by = stone_b["x_mm"], handed * stone_b["y_mm"]
        d_plan = math.hypot(bx - ax, by - ay)
        d_base = math.hypot(pose_b.x - pose_a.x, pose_b.y - pose_a.y)
        if d_plan < 300:
            raise SystemExit("reference stones are less than 300 mm apart in the plan: pick two far apart")
        yaw = math.degrees(math.atan2(pose_b.y - pose_a.y, pose_b.x - pose_a.x) - math.atan2(by - ay, bx - ax))
        scale_err = d_base - d_plan
    else:
        if plan_x_xy is None:
            raise SystemExit("one reference pose only: give --plan-x-xy DX DY (plan +x in robot base x/y)")
        yaw = math.degrees(math.atan2(plan_x_xy[1], plan_x_xy[0]))
        scale_err = None
    yaw = (yaw + 180) % 360 - 180
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    bed = {"x0": pose_a.x - (c * ax - s * ay), "y0": pose_a.y - (s * ax + c * ay), "yaw_deg": yaw, "handed": handed,
           "seat_z": pose_a.z if pose_b is None else (pose_a.z + pose_b.z) / 2,
           "ref_q": list(pose_a.q), "ref_conf": list(pose_a.conf), "ref_angle_deg": stone_a["angle_deg"],
           "ref_height_mm": stone_a["height_mm"]}
    if pose_b is not None:
        bed["check"] = {"distance_error_mm": round(scale_err, 1), "seat_z_difference_mm": round(pose_b.z - pose_a.z, 1)}
    return bed


def place_pose(bed: dict, stone: dict) -> Pose:
    """Tool pose with this plan stone seated."""
    c, s = math.cos(math.radians(bed["yaw_deg"])), math.sin(math.radians(bed["yaw_deg"]))
    px, py = stone["x_mm"], bed.get("handed", 1) * stone["y_mm"]
    turn = bed.get("handed", 1) * (stone["angle_deg"] - bed["ref_angle_deg"])
    q = rot_z(tuple(bed["ref_q"]), turn) if turn % 360 else tuple(bed["ref_q"])
    z = bed["seat_z"] + (stone["height_mm"] - bed.get("ref_height_mm", stone["height_mm"]))
    return Pose(bed["x0"] + c * px - s * py, bed["y0"] + s * px + c * py, z, q, tuple(bed["ref_conf"]))


def build(plan_stones: list, bed: dict, pick: Pose, pick_dir=(0.0, 0.0), pick_pitch=198.0, per_layer=None,
          layer_height=lay_row.STONE[2], start_layer=0, start_column=0, carry_z=None, clear=150.0) -> list:
    """The target list lay_row.run() takes: one entry per plan stone."""
    n = len(plan_stones)
    per_layer = per_layer or (n + start_column)
    if min(n + start_column, per_layer) > 1 and pick_dir == (0.0, 0.0):
        raise SystemExit("more than one stone per stack layer: give --pick-dir NAME or --pick-dir-xy dx dy")
    places = [place_pose(bed, s) for s in plan_stones]
    if carry_z is None:
        carry_z = max([pick.z + lay_row.FIRST_TOUCH_ABOVE_PRESSED] + [p.z for p in places]) + clear
    out = []
    for i, (s, pl) in enumerate(zip(plan_stones, places)):
        k = i + start_column
        col, layer = k % per_layer, start_layer + k // per_layer
        pk = pick.moved(col * pick_pitch * pick_dir[0], col * pick_pitch * pick_dir[1], -layer * layer_height)
        out.append({"stone": int(s["laying_order"]), "column": col, "layer": layer, "pick": pk, "place": pl,
                    "carry_z": carry_z, "plan": {"x_mm": s["x_mm"], "y_mm": s["y_mm"], "angle_deg": s["angle_deg"],
                                                 "zone": s.get("zone")}})
    return out


def warnings(plan: dict, bed: dict | None) -> list:
    w = []
    real = plan.get("parameters", {}).get("real_interior_size_mm")
    if real and abs(real - REAL_BED_MM) > 5:
        w.append(f"the plan spans {real:g} mm but the bed is {REAL_BED_MM:g} mm: far stones will not fit; "
                 "lay close to the reference stones until the plan is fixed")
    if plan.get("position_assumed") or plan.get("parameters", {}).get("ellipse", {}).get("position_assumed"):
        w.append("the plan's manhole position is a placeholder: keep away from the manhole")
    chk = (bed or {}).get("check")
    if chk and abs(chk["distance_error_mm"]) > 10:
        w.append(f"calibration: the two reference poses are {chk['distance_error_mm']:+.0f} mm off the plan distance")
    if chk and abs(chk["seat_z_difference_mm"]) > 8:
        w.append(f"calibration: the two seat heights differ by {chk['seat_z_difference_mm']:+.0f} mm (bed not level)")
    return w


# ---- command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Lay stones from the paving plan (see the docstring for the steps).")
    ap.add_argument("--plan", type=Path, default=PLAN)
    ap.add_argument("--bed", type=Path, default=BED)
    ap.add_argument("--positions", type=Path, default=POSITIONS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="write bed_in_base.json from taught poses on known plan stones")
    c.add_argument("pose_a"), c.add_argument("order_a", type=int)
    c.add_argument("pose_b", nargs="?"), c.add_argument("order_b", nargs="?", type=int)
    c.add_argument("--plan-x-xy", nargs=2, type=float, metavar=("DX", "DY"))
    c.add_argument("--mirrored", action="store_true", help="the plan is a mirror image of the real bed")
    ls = sub.add_parser("list", help="show plan stones and their robot targets")
    ls.add_argument("--orders", required=True)
    ly = sub.add_parser("lay", help="pick from the stack and lay the chosen plan stones")
    ly.add_argument("pick", help="positions.json name: tool pose PRESSED on the first stack stone")
    selection = ly.add_mutually_exclusive_group(required=True)
    selection.add_argument("--orders", help='plan laying_order numbers, e.g. "13-15" or "13,14,20"')
    selection.add_argument("--bed-observation", type=Path,
                           help="offline only: select one empty slot next to a laid stone from camera-result JSON")
    ly.add_argument("--squares", action="store_true", help="include square stones (pick side must then hold squares)")
    ly.add_argument("--pick-dir"), ly.add_argument("--pick-dir-xy", nargs=2, type=float, metavar=("DX", "DY"))
    ly.add_argument("--pick-pitch", type=float, default=198.0)
    ly.add_argument("--per-layer", type=int), ly.add_argument("--start-layer", type=int, default=0)
    ly.add_argument("--start-column", type=int, default=0, help="stack spots already taken from this layer")
    ly.add_argument("--pick-z-offset", type=float, default=0.0)
    ly.add_argument("--place-z-offset", type=float, default=0.0)
    ly.add_argument("--carry-z", type=float), ly.add_argument("--clear", type=float, default=150.0)
    ly.add_argument("--carry-speed", type=float, default=Recipe.carry_speed)
    ly.add_argument("--real", action="store_true"), ly.add_argument("--sim", action="store_true")
    ly.add_argument("--held-check", choices=["ask", "auto"])
    ly.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    observation_path = getattr(a, "bed_observation", None)
    if observation_path and a.real:
        ap.error("--bed-observation uses saved camera results. Use --dry-run, --sim, or the fake robot.")

    plan = load_plan(a.plan)
    store = json.loads(a.positions.read_text()) if a.positions.exists() else {}

    if a.cmd == "calibrate":
        sa = plan["by_order"][a.order_a]
        if (a.pose_b is None) != (a.order_b is None):
            ap.error("give both a second pose and its plan order, or neither")
        bed = calibrate(sa, load_pose(store, a.pose_a),
                        plan["by_order"][a.order_b] if a.pose_b else None,
                        load_pose(store, a.pose_b) if a.pose_b else None,
                        a.plan_x_xy, -1 if a.mirrored else 1)
        bed["made"] = time.strftime("%Y-%m-%d %H:%M:%S")
        bed["from"] = {"pose_a": a.pose_a, "order_a": a.order_a, "pose_b": a.pose_b, "order_b": a.order_b}
        a.bed.parent.mkdir(parents=True, exist_ok=True)
        a.bed.write_text(json.dumps(bed, indent=1))
        print(f"bed origin in base: ({bed['x0']:.1f}, {bed['y0']:.1f}), plan +x turned {bed['yaw_deg']:.2f} deg, "
              f"seat z {bed['seat_z']:.1f} -> {a.bed}")
        for w in warnings(plan, bed):
            print("WARNING:", w)
        return 0

    if not a.bed.exists():
        raise SystemExit(f"{a.bed} missing: run 'python3 scripts/paving.py plan calibrate' first")
    bed = json.loads(a.bed.read_text())
    if observation_path:
        try:
            stones = local_candidates(plan, json.loads(observation_path.read_text()), a.squares)
        except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
            ap.error(f"Invalid bed observation or plan geometry: {exc}")
        if not stones:
            print("No visible empty slot shares an edge with a visible laid stone.")
            return 1
    else:
        stones, notes = select(plan, parse_orders(a.orders), getattr(a, "squares", True))
        for note in notes:
            print("note:", note)
    for w in warnings(plan, bed):
        print("WARNING:", w)

    if a.cmd == "list":
        print(" order  type         plan x    plan y  angle |  base x   base y   tool z")
        for s in stones:
            p = place_pose(bed, s)
            print(f"{s['laying_order']:6d}  {s['type']:11s} {s['x_mm']:7.1f}  {s['y_mm']:8.1f}  {s['angle_deg']:5g} |"
                  f" {p.x:7.1f}  {p.y:7.1f}  {p.z:7.1f}")
        return 0

    if not stones:
        print("nothing to lay")
        return 1
    if a.real and a.sim:
        ap.error("--real or --sim, not both")
    bed["seat_z"] += a.place_z_offset
    pick = load_pose(store, a.pick).moved(dz=a.pick_z_offset)
    pick_dir = (lay_row.direction(pick, toward=load_pose(store, a.pick_dir)) if a.pick_dir else
                lay_row.direction(pick, xy=a.pick_dir_xy) if a.pick_dir_xy else (0.0, 0.0))
    recipe = Recipe(carry_speed=a.carry_speed)

    def targets_for(selected):
        return build(selected, bed, pick, pick_dir, a.pick_pitch, a.per_layer, lay_row.STONE[2], a.start_layer,
                     a.start_column, a.carry_z, a.clear)

    if observation_path:
        box = LAST_REAL_BOX
        if a.sim and not a.dry_run:
            from .robot.sim import BOX
            box = BOX
        for stone in stones:
            targets = targets_for([stone])
            if not check_plan(targets, box, recipe):
                print(f"Selected order {stone['laying_order']} from the visible patch.")
                break
        else:
            print("No visible empty slot beside a laid stone passed the workspace and carry-height checks.")
            return 1
    else:
        targets = targets_for(stones)
    kind = "real" if a.real else "sim" if a.sim else "fake"
    print(f"robot: {kind} | plan {a.plan.name}, {len(targets)} stones (plan orders {[t['stone'] for t in targets]})")
    print_plan(targets, recipe)
    if a.dry_run:
        bad = check_plan(targets, LAST_REAL_BOX, recipe)
        print("\n".join(["PROBLEMS (box = the one last used on the robot, 28 Nov):"] + bad) if bad else
              "dry run: targets are inside the box last used on the robot (28 Nov); nothing moved")
        return 1 if bad else 0

    if kind == "fake":
        from .robot import fake
        fake.LIMITS.update(LAST_REAL_BOX)
    robot = connect(fake=(kind == "fake"), sim=True if kind == "sim" else False)
    try:
        bad = check_plan(targets, lay_row.workspace_box(robot), recipe)
        if bad:
            print("\n".join(["PLAN REFUSED, nothing moved:"] + bad))
            return 1
        st = robot.state()
        if not st.ready_to_move:
            print(f"robot not ready: {st.ctrl_state}, mode {st.op_mode}, RAPID running={st.rapid_running}")
            return 1
        held = lay_row.held_ask if (a.held_check or ("ask" if a.real else "auto")) == "ask" else lay_row.held_auto
        confirm = (lambda text: input(text).strip().lower() == "y") if a.real else None
        log_path = LOG_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{kind}.json"
        meta = {"robot": kind, "plan": str(a.plan), "bed": bed, "orders": [t["stone"] for t in targets]}
        if observation_path:
            meta["bed_observation"] = str(observation_path)
        log = run(robot, targets, recipe, held, confirm, log_path, meta=meta)
        print(f"{log['placed']} of {len(targets)} stones placed, result: {log['result']}; log {log_path}")
        return 0 if log["result"] == "done" else 2
    finally:
        robot.close()


if __name__ == "__main__":
    sys.exit(main())
