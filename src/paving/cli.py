"""Controller setup, read-only status and taught-position commands."""
import argparse
import json
import sys
import time

from .config import POSITIONS, REPO
from .robot import Pose, RobotError, connect

MODULE_FILE = REPO / "src/rapid/PavingServer.mod"


def status(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args(argv)
    robot = connect(fake=a.fake)
    try:
        st = robot.state()
        p = robot.pose()
        print(f"controller : {st.ctrl_state}")
        print(f"mode       : {st.op_mode}")
        print(f"RAPID      : {'running' if st.rapid_running else 'stopped'}")
        print(f"tool point : x={p.x:.1f}  y={p.y:.1f}  z={p.z:.1f} mm")
        print(f"orientation: q=({', '.join(f'{v:.3f}' for v in p.q)})  conf={p.conf}")
        print(f"ready to move: {'yes' if st.ready_to_move else 'no'}")
        if not a.fake:
            try:
                print(f"PavingServer loaded: yes (status {robot.read('status')}, {robot.read('status_msg')})")
            except RobotError:
                print("PavingServer loaded: no")
    finally:
        robot.close()


def step(text, fn, *args):
    print(f"- {text} ...", end=" ", flush=True)
    try:
        fn(*args)
        print("ok")
        return True
    except RobotError as e:
        print(f"FAILED: {e}")
        return False


def setup(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["install", "start", "leave"])
    a = ap.parse_args(argv)
    robot = connect()
    try:
        st = robot.state()
        print(f"robot: {st.ctrl_state}, mode {st.op_mode}, RAPID {'running' if st.rapid_running else 'stopped'}")
        if a.action == "install":
            if st.rapid_running:
                step("stop program", robot.stop_program)
            step("load PavingServer.mod", robot.install_module, str(MODULE_FILE)) \
                and step("program pointer to PavingMain", robot.pp_to_routine)
        elif a.action == "start":
            # PP reset first: after a stop or collision, a plain start would resume the interrupted move
            step("program pointer to PavingMain", robot.pp_to_routine) and step("start program", robot.start_program)
        else:
            if st.rapid_running:
                step("stop program", robot.stop_program)
            if robot.module_loaded():
                step("unload PavingServer", robot.uninstall_module)
            step("program pointer back to main", robot.pp_to_main)
        print(f"PavingServer loaded: {'yes' if robot.module_loaded() else 'no'}")
    finally:
        robot.close()


def load_positions() -> dict:
    return json.loads(POSITIONS.read_text()) if POSITIONS.exists() else {}


def positions(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["save", "list", "goto"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("note", nargs="?", default="")
    ap.add_argument("--speed", type=float, default=30.0)
    a = ap.parse_args(argv)
    store = load_positions()

    if a.action == "list":
        for name, p in store.items():
            print(f"{name:20s} x={p['x']:.1f} y={p['y']:.1f} z={p['z']:.1f}  {p.get('saved', '')}  {p.get('note', '')}")
        return
    if not a.name:
        sys.exit("give a name")

    robot = connect()
    try:
        if a.action == "save":
            p = robot.pose()
            joints = robot.rws.first_state(robot.rws.get("/rw/motionsystem/mechunits/ROB_1/jointtarget"))
            store[a.name] = {"x": p.x, "y": p.y, "z": p.z, "q": list(p.q), "conf": list(p.conf),
                             "joints": [float(joints[f"rax_{i}"]) for i in range(1, 7)],
                             "saved": time.strftime("%Y-%m-%d %H:%M"), "note": a.note}
            POSITIONS.parent.mkdir(parents=True, exist_ok=True)
            POSITIONS.write_text(json.dumps(store, indent=2))
            print(f"saved {a.name}: x={p.x:.1f} y={p.y:.1f} z={p.z:.1f}")
        else:
            s = store[a.name]
            target = Pose(s["x"], s["y"], s["z"], tuple(s["q"]), tuple(s["conf"]))
            here = robot.pose()
            if input(f"move from ({here.x:.0f}, {here.y:.0f}, {here.z:.0f}) to {a.name} "
                     f"({target.x:.0f}, {target.y:.0f}, {target.z:.0f}) at {a.speed:g} mm/s? [y/N] ") != "y":
                print("stopped")
                return
            robot.move(target, speed=a.speed)
            print("arrived")
    except RobotError as e:
        print(f"robot refused: {e}")
    finally:
        robot.close()
