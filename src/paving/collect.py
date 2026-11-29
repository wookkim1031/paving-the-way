"""Collect manual grab data on the stone stack: episodes, stone labels, suggestions, one record per stone.

Works WITHOUT the camera calibration: the grid of the stack is learned from the arm's own hand-set poses and the
known brick size (195 x 95 x 78 mm, so 198 mm per stone along a row and 98 mm across, with joints).

Labels: L<layer>-R<row>-C<col>. L1 = the top layer the anchor is on, L2 = one layer lower. Rows count along the
stone's long side, columns across it, both from the ANCHOR stone (L1-R1-C1). The first three stones teach the grid:
    1. anchor  L1-R1-C1   any top-layer stone at a corner of the stack
    2. L1-R2-C1           the next stone along its LONG side
    3. L1-R1-C2           the next stone ACROSS (side by side)
After that `next` suggests stones spread over the layer and says where it expects each one.

Per stone: put the camera above it and type `scan` (optional, saves picture + depth), then hand-guide the gripper
onto it (cups in the middle, flat, pressed as for a real grip) and type `set`. Test the grip if you like and type
`held y` or `held n`. `hole` marks a suggested place with no stone (that is map data too).

Run it in a terminal on the robot laptop (interactive):
    python3 scripts/collect.py                          then type commands, `help` lists them
or one command at a time (this is how the assistant drives it over SSH):
    python3 scripts/collect.py ep 1                     start or continue episode 1
    python3 scripts/collect.py next                     which stone to do now
    python3 scripts/collect.py set                      save the hand-set grab for the current stone
    python3 scripts/collect.py set L1-R2-C3             ... for a stone you chose yourself
    python3 scripts/collect.py list                     everything recorded in this episode, with the deviations

Read-only on the robot: it never moves the arm or switches the vacuum. Data: data/runs/collect/epNN/.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import sys
import time
from pathlib import Path

import numpy as np

from .config import RUNS

PITCH_ALONG, PITCH_ACROSS, LAYER = 198.0, 98.0, 78.0
ROOT = RUNS / "collect"
STATE = ROOT / "state.json"
SPREAD = [(2, 1), (1, 2), (1, 3), (3, 1), (2, 2), (3, 3), (1, 4), (3, 2), (2, 3), (2, 4), (3, 4), (1, 5), (4, 1),
          (4, 2), (4, 3), (4, 4), (2, 5), (3, 5), (1, 6), (4, 5)]


# ---------------------------------------------------------------- labels and files
def parse_label(text: str) -> tuple:
    """'L1-R2-C3', 'l1 r2 c3', 'R2C3' (layer 1), and negatives such as 'L-1-R0-C4' or 'L1-R-1-C1' -> (layer, row, col).
    Rows and layers count from the anchor (L1-R1-C1), so places on its other side get 0 or negative numbers."""
    t = text.upper().replace(" ", "")
    m = re.fullmatch(r"(?:L(-?\d+)-?)?R(-?\d+)-?C(-?\d+)", t)
    if not m:
        raise ValueError(f"not a stone label: {text!r} (use e.g. L1-R2-C3)")
    return (int(m.group(1) or 1), int(m.group(2)), int(m.group(3)))


def label(lrc: tuple) -> str:
    return f"L{lrc[0]}-R{lrc[1]}-C{lrc[2]}"


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"episode": None, "current": None}


def save_state(st: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=1))


def ep_dir(n: int) -> Path:
    return ROOT / f"ep{n:02d}"


def load_records(n: int) -> list:
    f = ep_dir(n) / "stones.json"
    return json.loads(f.read_text()) if f.exists() else []


def save_records(n: int, recs: list) -> None:
    ep_dir(n).mkdir(parents=True, exist_ok=True)
    (ep_dir(n) / "stones.json").write_text(json.dumps(recs, indent=1))


# ---------------------------------------------------------------- the grid, learned from hand-set poses
def grabs(recs: list) -> dict:
    """label tuple -> the latest hand-set grab record."""
    out = {}
    for r in recs:
        if r["kind"] == "set":
            out[tuple(r["lrc"])] = r
    return out


def tool_x_dir(q) -> np.ndarray:
    """Base x/y direction of tool x (the gripper's row of cups = the stone's long side)."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    v = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z)])
    return v / max(np.linalg.norm(v), 1e-9)


def learn_grid(recs: list) -> dict | None:
    """Anchor position plus the base x/y step per row (u) and per column (v), and the height per layer.
    Before two neighbours are set, u comes from the gripper's orientation and v is unknown (sign)."""
    g = grabs(recs)
    if (1, 1, 1) not in g:
        return None
    a = g[(1, 1, 1)]
    A = np.array(a["tool"][:2])
    u = tool_x_dir(a["q"]) * PITCH_ALONG
    v = None
    learned = []
    pts = [(lrc, np.array(r["tool"][:2])) for lrc, r in g.items() if lrc != (1, 1, 1)]
    rows = [(lrc, p) for lrc, p in pts if lrc[1] != 1 or lrc[2] == 1]
    if any(lrc[1] != 1 for lrc, _ in pts) and any(lrc[2] != 1 for lrc, _ in pts):
        M = np.array([[lrc[1] - 1, lrc[2] - 1] for lrc, _ in pts], float)       # least squares over every set stone
        Y = np.array([p - A for _, p in pts])
        sol, *_ = np.linalg.lstsq(M, Y, rcond=None)
        u, v = sol[0], sol[1]
        learned = ["rows", "columns"]
    elif any(lrc[2] == 1 and lrc[1] != 1 for lrc, _ in pts):
        lrc, p = next((lrc, p) for lrc, p in pts if lrc[2] == 1 and lrc[1] != 1)
        u = (p - A) / (lrc[1] - 1)
        learned = ["rows"]
    if v is None and any(lrc[2] != 1 and lrc[1] == 1 for lrc, _ in pts):
        lrc, p = next((lrc, p) for lrc, p in pts if lrc[2] != 1 and lrc[1] == 1)
        v = (p - A) / (lrc[2] - 1)
        learned.append("columns")
    if v is None:                                     # perpendicular to the rows, side not known yet
        v = np.array([-u[1], u[0]]) / max(np.linalg.norm(u), 1e-9) * PITCH_ACROSS
    del rows
    return {"anchor": A.tolist(), "anchor_z": a["tool"][2], "u": np.asarray(u).tolist(), "v": np.asarray(v).tolist(),
            "learned": learned, "q": a["q"], "conf": a["conf"]}


def predict(grid: dict, lrc: tuple) -> list:
    """Expected hand-set tool position (x, y, z) for a stone label."""
    p = np.array(grid["anchor"]) + (lrc[1] - 1) * np.array(grid["u"]) + (lrc[2] - 1) * np.array(grid["v"])
    return [float(p[0]), float(p[1]), float(grid["anchor_z"] - (lrc[0] - 1) * LAYER)]


def deviation(grid: dict, lrc: tuple, tool) -> dict:
    """Hand-set minus predicted, split along the row and across it (mm), and in height."""
    pred = predict(grid, lrc)
    d = np.array(tool[:2]) - np.array(pred[:2])
    ua = np.array(grid["u"]) / max(np.linalg.norm(grid["u"]), 1e-9)
    va = np.array([-ua[1], ua[0]])
    return {"along_mm": round(float(d @ ua), 1), "across_mm": round(float(d @ va), 1),
            "height_mm": round(float(tool[2] - pred[2]), 1)}


def suggest(recs: list, grid: dict | None) -> tuple | None:
    if grid is None:
        return (1, 1, 1)
    done = {tuple(r["lrc"]) for r in recs if r["kind"] in ("set", "hole", "skip")}
    for rc in SPREAD:
        lrc = (1, rc[0], rc[1])
        if lrc not in done:
            return lrc
    return None


def why(lrc: tuple, grid: dict | None) -> str:
    if lrc == (1, 1, 1):
        return "ANCHOR: any top-layer stone at a corner of the stack. Everything else is counted from it."
    if lrc == (1, 2, 1):
        return "the next stone along the anchor's LONG side (teaches the row direction)"
    if lrc == (1, 1, 2):
        return "the next stone ACROSS from the anchor, side by side (teaches the column direction)"
    return "spread over the layer"


# ---------------------------------------------------------------- robot and camera (read-only)
def read_robot() -> dict:
    from .robot import connect
    r = connect()
    try:
        p, st = r.pose(), r.state()
        rec = {"tool": [p.x, p.y, p.z], "q": list(p.q), "conf": list(p.conf), "mode": st.op_mode, "ctrl": st.ctrl_state}
        try:
            rec["joints"] = r.joints()
        except Exception:
            pass
        try:
            rec["suction_DO1"] = r.rws.first_state(r.rws.get("/rw/iosystem/signals/ABB_Scalable_IO_0_DO1")).get("lvalue")
        except Exception:
            pass
        return rec
    finally:
        r.close()


def take_scan(out: Path, name: str) -> dict:
    from . import stack
    from .robot import connect
    r = connect()
    try:
        he = json.loads(stack.first_file(stack.HANDEYE_CANDIDATES).read_text())
        sc = stack.grab_scan(r, stack.site(), he, name, out)
        p = r.pose()
        return {"file": name, "tool": [p.x, p.y, p.z], "q": list(p.q), "depth_points": int(len(sc.B))}
    finally:
        r.close()


# ---------------------------------------------------------------- commands
class Collector:
    def __init__(self, robot_reader=read_robot, scanner=take_scan, out=print):
        self.read_robot, self.scanner, self.out = robot_reader, scanner, out

    def _need_ep(self, st):
        if st.get("episode") is None:
            raise SystemExit("no episode yet: type `ep 1`")
        return st["episode"]

    def _record(self, ep, rec):
        recs = load_records(ep)
        recs.append({**rec, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        save_records(ep, recs)
        return recs

    def ep(self, n):
        st = load_state()
        st["episode"], st["current"] = int(n), None
        save_state(st)
        recs = load_records(int(n))
        self.out(f"episode {int(n)}: {sum(1 for r in recs if r['kind'] == 'set')} grabs recorded so far, data in {ep_dir(int(n))}")
        self.next()

    def next(self):
        st = load_state()
        ep = self._need_ep(st)
        recs = load_records(ep)
        grid = learn_grid(recs)
        lrc = suggest(recs, grid)
        if lrc is None:
            self.out("all suggested places done: choose one yourself, e.g. `set L1-R5-C2`, or `ep 2` for a new episode")
            return
        st["current"] = list(lrc)
        save_state(st)
        where = ""
        if grid is not None and lrc != (1, 1, 1):
            x, y, z = predict(grid, lrc)
            known = "learned" if ("rows" in grid["learned"] and (lrc[2] == 1 or "columns" in grid["learned"])) else "guessed"
            where = f"  expected tool about ({x:.0f}, {y:.0f}, {z:.0f}) [{known}]"
        self.out(f"NEXT: {label(lrc)}: {why(lrc, grid)}{where}")
        self.out("  camera above it -> `scan` (optional); gripper on it -> `set`; no stone there -> `hole`")

    def _target(self, st, given):
        if given:
            lrc = parse_label(given)
            st["current"] = list(lrc)
            save_state(st)
            return lrc
        if st.get("current") is None:
            raise SystemExit("no current stone: type `next` or give a label, e.g. `set L1-R2-C3`")
        return tuple(st["current"])

    def scan(self, given=None):
        st = load_state()
        ep = self._need_ep(st)
        lrc = self._target(st, given)
        n = 1 + sum(1 for r in load_records(ep) if r["kind"] == "scan")
        name = f"{n:02d}_{label(lrc)}"
        info = self.scanner(ep_dir(ep), name)
        self._record(ep, {"kind": "scan", "lrc": list(lrc), "label": label(lrc), **info})
        self.out(f"scan {n} for {label(lrc)} saved ({info.get('depth_points', '?')} depth points); now put the gripper on it and type `set`")

    def set(self, given=None):
        st = load_state()
        ep = self._need_ep(st)
        lrc = self._target(st, given)
        robot = self.read_robot()
        recs = load_records(ep)
        grid = learn_grid(recs)
        rec = {"kind": "set", "lrc": list(lrc), "label": label(lrc), **robot}
        if grid is not None and lrc != (1, 1, 1):
            rec["predicted"] = [round(v, 1) for v in predict(grid, lrc)]
            rec["deviation"] = deviation(grid, lrc, robot["tool"])
        recs = self._record(ep, rec)
        t = robot["tool"]
        msg = f"saved {label(lrc)}: tool ({t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f})"
        if "deviation" in rec:
            d = rec["deviation"]
            msg += f"; vs expected: along {d['along_mm']:+.0f} mm, across {d['across_mm']:+.0f} mm, height {d['height_mm']:+.0f} mm"
        if robot.get("suction_DO1") == "0":
            msg += "  (suction is ON)"
        self.out(msg)
        g = learn_grid(recs)
        if g and lrc in ((1, 2, 1), (1, 1, 2)):
            self.out(f"  grid now knows: {', '.join(g['learned']) or 'nothing yet'}"
                     + (f"; row step {np.linalg.norm(g['u']):.0f} mm (stone 195 + joint)" if "rows" in g["learned"] else "")
                     + (f", column step {np.linalg.norm(g['v']):.0f} mm (stone 95 + joint)" if "columns" in g["learned"] else ""))
        self.next()

    def hole(self, given=None):
        st = load_state()
        ep = self._need_ep(st)
        lrc = self._target(st, given)
        self._record(ep, {"kind": "hole", "lrc": list(lrc), "label": label(lrc)})
        self.out(f"{label(lrc)}: no stone there (recorded)")
        self.next()

    def skip(self, given=None):
        st = load_state()
        ep = self._need_ep(st)
        lrc = self._target(st, given)
        self._record(ep, {"kind": "skip", "lrc": list(lrc), "label": label(lrc)})
        self.out(f"{label(lrc)}: skipped")
        self.next()

    def held(self, answer):
        st = load_state()
        ep = self._need_ep(st)
        recs = load_records(ep)
        last = next((r for r in reversed(recs) if r["kind"] == "set"), None)
        if last is None:
            raise SystemExit("no grab recorded yet")
        ok = str(answer).lower().startswith(("y", "j"))
        self._record(ep, {"kind": "held", "lrc": last["lrc"], "label": last["label"], "held": ok})
        self.out(f"{last['label']}: held = {'yes' if ok else 'NO'}")

    def note(self, text):
        st = load_state()
        ep = self._need_ep(st)
        lrc = st.get("current") or [0, 0, 0]
        self._record(ep, {"kind": "note", "lrc": lrc, "label": label(lrc) if lrc != [0, 0, 0] else "-", "text": text})
        self.out("note saved")

    def list(self):
        st = load_state()
        ep = self._need_ep(st)
        recs = load_records(ep)
        grid = learn_grid(recs)
        g = grabs(recs)
        heldmap = {tuple(r["lrc"]): r["held"] for r in recs if r["kind"] == "held"}
        scans = {tuple(r["lrc"]) for r in recs if r["kind"] == "scan"}
        holes = [r["label"] for r in recs if r["kind"] == "hole"]
        self.out(f"episode {ep}: {len(g)} grabs, {len(scans)} stones with a scan, {len(holes)} holes")
        self.out(f"{'stone':12} {'tool x':>8} {'y':>8} {'z':>8} | {'along':>6} {'across':>6} {'height':>6} | scan held")
        devs = []
        for lrc in sorted(g):
            r = g[lrc]
            t = r["tool"]
            d = deviation(grid, lrc, t) if grid and lrc != (1, 1, 1) else None
            if d:
                devs.append(d)
            dv = f"{d['along_mm']:+6.0f} {d['across_mm']:+6.0f} {d['height_mm']:+6.0f}" if d else f"{'anchor':>20}"
            h = {True: "yes", False: "NO"}.get(heldmap.get(lrc), "-")
            self.out(f"{label(lrc):12} {t[0]:8.1f} {t[1]:8.1f} {t[2]:8.1f} | {dv} | {'yes' if lrc in scans else '-':>4} {h:>4}")
        if holes:
            self.out("holes: " + ", ".join(holes))
        if grid:
            self.out(f"grid: row step {np.linalg.norm(grid['u']):.0f} mm, column step {np.linalg.norm(grid['v']):.0f} mm "
                     f"({'learned: ' + ', '.join(grid['learned']) if grid['learned'] else 'not learned yet'})")
        if len(devs) >= 2:
            a = np.array([[d["along_mm"], d["across_mm"], d["height_mm"]] for d in devs])
            self.out(f"spread of the hand-set grabs around the grid: along {a[:, 0].std():.0f} mm, across {a[:, 1].std():.0f} mm, "
                     f"height {a[:, 2].std():.0f} mm (n={len(devs)})")

    def status(self):
        st = load_state()
        self.out(f"episode {st.get('episode')}, current stone {label(tuple(st['current'])) if st.get('current') else '-'}")
        r = self.read_robot()
        t = r["tool"]
        self.out(f"robot {r['ctrl']} {r['mode']}, tool ({t[0]:.0f}, {t[1]:.0f}, {t[2]:.0f}), suction output {r.get('suction_DO1', '?')} (0 = on)")


HELP = """commands:
  ep N            start or continue episode N          next            which stone to do now
  scan [LABEL]    camera picture + depth now            set [LABEL]     save the hand-set grab (gripper on the stone)
  hole [LABEL]    no stone at that place                skip [LABEL]    leave it out
  held y|n        did the last grab hold                note TEXT       free text
  list            everything in this episode            status          episode, current stone, robot
  help, q         this text, quit
  LABEL looks like L1-R2-C3 (layer, row along the long side, column across; R1C1 = the anchor)"""


def run_line(c: Collector, line: str) -> bool:
    parts = shlex.split(line)
    if not parts:
        return True
    cmd, args = parts[0].lower(), parts[1:]
    if cmd in ("q", "quit", "exit"):
        return False
    if cmd in ("h", "help", "?"):
        c.out(HELP)
        return True
    if cmd == "note":
        c.note(" ".join(args))
        return True
    if re.fullmatch(r"(l\d+-?)?r\d+-?c\d+", cmd.replace(" ", "")):     # typing just a label selects that stone
        st = load_state()
        st["current"] = list(parse_label(cmd))
        save_state(st)
        c.out(f"current stone: {label(tuple(st['current']))}")
        return True
    fn = {"ep": c.ep, "episode": c.ep, "next": c.next, "n": c.next, "scan": c.scan, "s": c.scan, "set": c.set, "g": c.set,
          "hole": c.hole, "skip": c.skip, "held": c.held, "list": c.list, "l": c.list, "status": c.status}.get(cmd)
    if fn is None:
        c.out(f"unknown command {cmd!r}; `help` lists them")
        return True
    fn(*args)
    return True


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    c = Collector()
    if argv and argv[0] not in ("-i", "--interactive"):
        try:
            run_line(c, " ".join(shlex.quote(a) for a in argv))
        except (SystemExit, ValueError) as e:
            print(e)
            return 1
        return 0
    print("stone data collection. `help` lists the commands, `q` quits.")
    st = load_state()
    if st.get("episode") is not None:
        print(f"continuing episode {st['episode']}")
    while True:
        try:
            line = input("collect> ")
        except EOFError:
            break
        try:
            if not run_line(c, line):
                break
        except (SystemExit, ValueError) as e:
            print(e)
        except Exception as e:  # a robot or camera hiccup must not end the session
            print(f"error: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
