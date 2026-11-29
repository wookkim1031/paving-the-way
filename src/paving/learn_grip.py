"""Learn the grab from the operator's corrections: the camera chooses a stone, the arm goes down onto it, the operator
pushes the gripper to the right spot by hand if needed, and the gripper offset is updated from that correction.

    scripts/paving.py learn-grip [-n ROUNDS] [--gain 0.7]

Each round:
1. camera pick (pick3, run3's picker): pile view -> close look -> closest stone that passes the grip checks;
2. the arm goes above the stone and down to the pressed height, suction OFF;
3. the program waits (Enter). If the cups are not centred: switch to manual, guide the cups onto the middle of the
   stone (pressed as for a real grip) and press Enter STILL IN MANUAL - the position is read there, because the
   switch to Auto + motors on shifts the arm a little; then Auto + motors on and Enter again (restarts at PavingMain);
4. the difference between where the arm went and where you put it, turned into the stone's own frame, corrects the
   across/along offset (out_mm, along_mm in data/site/stack.json) by GAIN; every round is logged;
5. suction on, lift 40 mm, you answer whether it is held, then it is set back down where it was and released, lifted.
Never releases in the air.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from . import pick3, run, stack
from .config import DATA, POSITIONS, RUNS
from .robot import Pose, connect

SITE_FILE = DATA / "site" / "stack.json"
LOG = RUNS / "learn_grip" / "rounds.jsonl"


def correction(planned: Pose, actual: Pose, yaw: float) -> tuple:
    """(across, along) of the hand correction in the stone's frame, mm: how far the operator moved the tool."""
    return tuple(float(v) for v in stack.rz(-yaw, (actual.x - planned.x, actual.y - planned.y)))


def updated(out_mm: float, along_mm: float, corr: tuple, gain: float) -> tuple:
    """tool = centre - Rz(yaw) (out, along): moving the tool by +d means the offset was d too large."""
    return out_mm - gain * corr[0], along_mm - gain * corr[1]


def save_site(values: dict) -> None:
    s = json.loads(SITE_FILE.read_text()) if SITE_FILE.exists() else {}
    s.update(values)
    SITE_FILE.write_text(json.dumps(s, indent=1))


def restart_if_needed(robot) -> None:
    st = robot.state()
    if not st.rapid_running:
        robot.pp_to_routine("PavingMain", "PavingServer")   # never Play: PP to PavingMain avoids the regain move
        robot.start_program()
        time.sleep(2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="learn-grip", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--rounds", type=int, default=10)
    ap.add_argument("--gain", type=float, default=1.0, help="share of each correction applied (1.0 = all of it; "
                    "0.7 left 30 %% of the error after one round, 29 Nov)")
    ap.add_argument("--picker", choices=["depth-first", "dino"], default="depth-first")
    ap.add_argument("--positions", type=Path, default=POSITIONS)
    a = ap.parse_args(argv)
    store = json.loads(a.positions.read_text())
    recipe = run.Recipe()
    det = pick3.detector(a.picker)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    robot = connect()
    used = []                       # stones used in THIS run: the next round takes a different one
    # (stones of earlier runs are allowed again: 29 Nov 09:25 the only pickable stone was one used at 09:13)
    try:
        for k in range(1, a.rounds + 1):
            s = stack.site()
            print(f"\n=== round {k}: offset across {s['out_mm']:.1f} mm, along {s['along_mm']:.1f} mm")
            save = RUNS / "learn_grip" / f"{time.strftime('%Y%m%d-%H%M%S')}_r{k}"
            save.mkdir(parents=True, exist_ok=True)
            restart_if_needed(robot)
            pk, st = pick3.camera_pick(robot, store, save, s=s, det=det, box=run.workspace_box(robot), skip=used)
            if pk is None:
                print("no pickable stone: stop"); return 2
            used.append((st.x, st.y))
            here = robot.pose()
            robot.move(Pose(pk.x, pk.y, max(here.z, pk.z + 150), pk.q, pk.conf), speed=60, linear=True)
            robot.move(Pose(pk.x, pk.y, pk.z + recipe.hover, pk.q, pk.conf), speed=recipe.approach_speed, linear=True)
            robot.move(Pose(pk.x, pk.y, pk.z + recipe.press_last_mm, pk.q, pk.conf), speed=recipe.press_speed, linear=True)
            robot.move(pk, speed=recipe.press_last_speed, linear=True)
            input("Cups on the stone, suction OFF. If not centred: switch to MANUAL and guide the cups to the middle. "
                  "STILL IN MANUAL, press Enter (Ctrl-C ends) ")
            # read the taught position before Auto: switching to Auto + motors on shifts the arm a little (29 Nov)
            got = robot.pose()
            input("Position read. Now back to Auto + motors on (no Play), then press Enter ")
            restart_if_needed(robot)
            after = robot.pose()
            print(f"the switch to Auto moved the tool by {math.dist((got.x, got.y, got.z), (after.x, after.y, after.z)):.1f} mm")
            corr = correction(pk, got, st.yaw)
            moved = math.hypot(got.x - pk.x, got.y - pk.y)
            rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), round=k, stone=[st.x, st.y, st.top_z, st.yaw],
                       planned=[pk.x, pk.y, pk.z], actual=[got.x, got.y, got.z], correction_across_along=corr,
                       offset_before=[s["out_mm"], s["along_mm"]])
            if moved > 2.0:
                new = updated(s["out_mm"], s["along_mm"], corr, a.gain)
                save_site({"out_mm": round(new[0], 1), "along_mm": round(new[1], 1),
                           "note_out_mm": f"learned by learn-grip, round {k} {rec['time']}"})
                rec["offset_after"] = [round(new[0], 1), round(new[1], 1)]
                print(f"you moved the gripper {corr[0]:+.1f} across, {corr[1]:+.1f} along -> offset now "
                      f"{new[0]:.1f} / {new[1]:.1f}")
            else:
                rec["offset_after"] = rec["offset_before"]
                print("no correction needed: the grab was centred")
            robot.vacuum(True)
            time.sleep(recipe.settle_s)
            robot.move(Pose(got.x, got.y, got.z + recipe.check_lift, got.q, got.conf), speed=recipe.lift_speed, linear=True)
            rec["held"] = input("Lifted 40 mm. Is the stone held? [y/N] ").strip().lower() == "y"
            robot.move(Pose(got.x, got.y, got.z, got.q, got.conf), speed=5, linear=True)   # back where it was
            time.sleep(0.5)
            robot.vacuum(False)
            time.sleep(1.0)
            robot.move(Pose(got.x, got.y, got.z + 60, got.q, got.conf), speed=recipe.lift_speed, linear=True)
            with LOG.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"round {k} logged: held={rec['held']}")
    except KeyboardInterrupt:
        print("\nended by the operator")
    finally:
        robot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
