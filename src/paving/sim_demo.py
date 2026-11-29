"""Pick -> carry -> place sequence for checking a plan without the robot (simulator, RViz, or RobotStudio).

    ROBOT_SIM=1 python3 scripts/paving.py sim-demo                 simulated GoFa (watch it in RViz: ros/start.sh sim:=true rviz:=true)
    ROBOT_SIM=1 ROBOT_SIM_SPEED=0 python3 scripts/paving.py sim-demo   instant, only the checks
    python3 scripts/paving.py sim-demo --real                       same moves on whatever .env points at (RobotStudio VC or robot!)

The poses are the ones that worked on 28 Nov (left stack block, laying front view pose). Every step prints what
the robot would do. The simulator checks the workspace box, joint limits and wrist flips on straight lines.
"""
import argparse
import json
from .config import DATA
from .robot import Pose, RobotError, connect

PICK_HOVER_J = [-140.4, 62.2, 31.8, -139.5, 88.7, -85.6]     # over the left stack block, tool z 0
PICK_PRESSED_Z = -124.0
CARRY_Z = 150.0
PLACE = {"x": 123.2, "y": -582.3, "seat_z": -277.0}             # L-corner at the laying front (28 Nov look)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="use .env (RobotStudio virtual controller or the robot)")
    ap.add_argument("--turn", type=float, default=None, help="joint-1 turn for the carry (default: computed)")
    a = ap.parse_args(argv)
    r = connect(sim=None if a.real else True)
    tdir = DATA / "sim"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "targets.json").write_text(json.dumps([
        {"name": "pick", "x": -741.7, "y": -533.0, "z": PICK_PRESSED_Z},
        {"name": "place", "x": PLACE["x"], "y": PLACE["y"], "z": PLACE["seat_z"]}]))
    step = 0

    def do(text, fn):
        nonlocal step
        step += 1
        try:
            fn()
            print(f"{step:2d}. ok   {text}")
            return True
        except (RobotError, ValueError) as e:
            print(f"{step:2d}. STOP {text}: {e}")
            return False

    if not do("joint move over the left stack block", lambda: r.move_joints(PICK_HOVER_J, speed=150)):
        return
    p = r.pose()
    do("suction off", lambda: r.vacuum(False))
    if not do("down to the pressed height", lambda: r.move(Pose(p.x, p.y, PICK_PRESSED_Z, p.q, p.conf), speed=15)):
        return
    do("suction on", lambda: r.vacuum(True))
    if not do("lift straight up to carry height", lambda: r.move(Pose(p.x, p.y, CARRY_Z, p.q, p.conf), speed=30)):
        return
    # pull the arm in before turning, so the swing stays inside the workspace box (y >= -900)
    if not do("pull in toward the base before the turn", lambda: r.move(Pose(p.x * 0.75, p.y * 0.75, CARRY_Z, p.q, p.conf), speed=60)):
        return
    j = r.joints()
    import math
    want = math.degrees(math.atan2(PLACE["y"], PLACE["x"]))
    have = math.degrees(math.atan2(r.pose().y, r.pose().x))
    turn = a.turn if a.turn is not None else (want - have + 180) % 360 - 180
    if not do(f"carry: turn joint 1 only by {turn:+.1f} deg", lambda: r.turn_joint1(turn, speed=200)):
        return
    q = r.pose()
    if not do("straight to above the place spot", lambda: r.move(Pose(PLACE["x"], PLACE["y"], CARRY_Z, q.q, q.conf), speed=80)):
        return
    if not do("down fast to 30 mm above the seat", lambda: r.move(Pose(PLACE["x"], PLACE["y"], PLACE["seat_z"] + 30, q.q, q.conf), speed=60)):
        return
    if not do("down slowly to the seat", lambda: r.move(Pose(PLACE["x"], PLACE["y"], PLACE["seat_z"], q.q, q.conf), speed=5)):
        return
    do("suction off (block seated)", lambda: r.vacuum(False))
    do("lift away", lambda: r.move(Pose(PLACE["x"], PLACE["y"], PLACE["seat_z"] + 60, q.q, q.conf), speed=30))
    print("final joints", [round(v, 1) for v in r.joints()], "| block orientation changed by the joint-1 turn and the tool yaw")
    r.close()


if __name__ == "__main__":
    main()
