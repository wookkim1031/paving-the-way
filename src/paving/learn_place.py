"""Teach the camera where the paving-plan slots are from the hand-taught slots (like learn-grip does for picking).

While placing at taught slots (`scripts/paving.py row ... --place-list plan_143,... --learn-place`):
    before each set-down (stone held above its slot at carry height) and after the release (gripper raised again)
    the wrist camera takes a photo + depth; each is saved with the slot's taught pose and its plan coordinates.

Then, without the robot:
    python3 scripts/learn_place.py fit
1. fits plan millimetres -> robot base from every taught plan slot (positions plan_NNN; plan x, y and angle are in
   their notes): one turn and shift for the whole bed, one gripper offset per stone angle, and a height plane;
   prints each slot's residual, so a badly taught slot (e.g. plan_137's height) stands out;
2. measures every laid stone in the 'after' photos with the camera (run3's outlines) and compares it with its taught
   slot: that is the camera's placing error, and the data to correct it;
3. writes data/site/bed_from_slots.json and prints the predicted tool pose of untaught plan slots (--predict 147,156).
The taught slots stay the truth; the camera is trusted for untaught slots once its error is a few mm.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np

from . import stack
from .config import DATA, POSITIONS, REPO, RUNS
from .robot import Pose

OUT = RUNS / "learn_place"
BED_FILE = DATA / "site" / "bed_from_slots.json"
NOTE = re.compile(r"plan stone (\d+).*?x (-?\d+(?:\.\d+)?) y (-?\d+(?:\.\d+)?), (-?\d+) deg")


# ---------------------------------------------------------------- capture while placing
def capture_hooks(slot_names: list, store: dict, s: dict | None = None, grab=None, clear_mm: float = 250.0):
    """prepare_placement / place_held hooks for run.run: photo before the set-down and after the release."""
    from . import run
    s = s or stack.site()
    he = json.loads(stack.first_file(stack.HANDEYE_CANDIDATES).read_text())
    session = OUT / time.strftime("%Y%m%d-%H%M%S")
    session.mkdir(parents=True, exist_ok=True)
    state = {"i": 0}

    def shot(robot, tag):
        name = slot_names[state["i"]] if state["i"] < len(slot_names) else f"stone{state['i'] + 1}"
        scan = (grab or (lambda nm: stack.grab_scan(robot, s, he, nm, session)))(f"{name}_{tag}")
        p = robot.pose()
        slot = store.get(name, {})
        meta = dict(slot=name, tag=tag, time=time.strftime("%Y-%m-%d %H:%M:%S"), tool=[p.x, p.y, p.z], q=list(p.q),
                    taught=dict((k, slot.get(k)) for k in ("x", "y", "z", "q", "conf")), note=slot.get("note", ""))
        (session / f"{name}_{tag}.json").write_text(json.dumps(meta, indent=1))
        return scan

    def prepare_placement(pl):
        shot(hooks["robot"], "before")      # stone held above its slot at carry height
        return pl

    def place_held(robot, x, y, touch_z, q, conf, **kw):
        run.set_down(robot, x, y, touch_z, q, conf, **kw)
        seat = touch_z + run.FIRST_TOUCH_ABOVE_PRESSED
        robot.move(Pose(x, y, seat + clear_mm, q, conf), speed=20, linear=True)   # empty gripper, well clear
        shot(robot, "after")
        state["i"] += 1

    hooks = {"robot": None, "session": session}
    return hooks, prepare_placement, place_held


# ---------------------------------------------------------------- fit
def taught_slots(store: dict) -> list:
    rows = []
    for name, v in store.items():
        m = NOTE.search(v.get("note", "")) if name.startswith("plan_") else None
        if m:
            rows.append(dict(name=name, stone=int(m.group(1)), px=float(m.group(2)), py=float(m.group(3)),
                             angle=int(m.group(4)) % 180, x=v["x"], y=v["y"], z=v["z"], q=v["q"], conf=v["conf"]))
    return rows


def fit_bed(rows: list, outlier_mm: float = 25.0) -> dict:
    """fit_bed_once, then without the slots that are more than OUTLIER_MM off (a slot taught on the wrong spot),
    repeated until none is; the dropped ones keep their residual against the final fit."""
    use = list(rows)
    while True:
        f = _fit_once(use)
        worst, err = max(zip(use, f["res"]), key=lambda re_: re_[1])
        if err <= outlier_mm or len(use) <= 4:
            break
        use = [r for r in use if r is not worst]          # drop the single worst slot, refit
    full = dict(f)
    P = np.array([[r["px"], -r["py"] if f["mirror"] else r["py"]] for r in rows])
    full["res"] = np.array([np.linalg.norm(f["R"] @ P[i] + f["t"][r["angle"]] - np.array([r["x"], r["y"]]))
                            for i, r in enumerate(rows)])
    full["used"] = [r["name"] for r in use]
    A = np.c_[[r["px"] for r in rows], [r["py"] for r in rows], np.ones(len(rows))]
    full["dz"] = np.array([r["z"] for r in rows]) - A @ f["z_coef"]
    return full


def _fit_once(rows: list) -> dict:
    """base_xy = R(theta) [mirror] plan_xy + t_angle, one t per stone angle (the gripper offset turns with the stone);
    z = a px + b py + c. Mirror chosen by the smaller residual."""
    best = None
    for mirror in (False, True):
        P = np.array([[r["px"], -r["py"] if mirror else r["py"]] for r in rows], float)
        B = np.array([[r["x"], r["y"]] for r in rows], float)
        groups = sorted({r["angle"] for r in rows})
        Pc, Bc = P.copy(), B.copy()
        for g in groups:
            m = np.array([r["angle"] == g for r in rows])
            Pc[m] -= P[m].mean(0); Bc[m] -= B[m].mean(0)
        H = Pc.T @ Bc
        theta = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        t = {g: (B[[r["angle"] == g for r in rows]] - P[[r["angle"] == g for r in rows]] @ R.T).mean(0) for g in groups}
        res = np.array([np.linalg.norm(R @ P[i] + t[r["angle"]] - B[i]) for i, r in enumerate(rows)])
        if best is None or res.mean() < best["res"].mean():
            best = dict(mirror=mirror, theta=theta, R=R, t=t, res=res)
    A = np.c_[[r["px"] for r in rows], [r["py"] for r in rows], np.ones(len(rows))]
    z = np.array([r["z"] for r in rows])
    keep = np.ones(len(rows), bool)
    for _ in range(3):                               # robust: drop slots more than 25 mm off the height plane
        coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
        dz = z - A @ coef
        keep = np.abs(dz) < 25
    best.update(z_coef=coef, dz=dz)
    return best


def predict(fit: dict, rows: list, px: float, py: float, angle: int) -> Pose:
    p = np.array([px, -py if fit["mirror"] else py])
    xy = fit["R"] @ p + fit["t"][angle % 180]
    z = float(fit["z_coef"] @ [px, py, 1.0])
    same = min((r for r in rows if r["angle"] == angle % 180), key=lambda r: math.hypot(r["px"] - px, r["py"] - py))
    return Pose(float(xy[0]), float(xy[1]), z, tuple(same["q"]), tuple(same["conf"]))


def plan_stones(plan_path: Path) -> dict:
    d = json.loads(plan_path.read_text())
    return {s["laying_order"]: s for s in d["stones"] if "laying_order" in s}


def measure_after(session_dirs: list, rows: list, s: dict) -> list:
    """Camera-measured laid stones vs their taught slots (stone centre = taught tool + gripper offset)."""
    from . import pick3
    det, out = None, []
    by_name = {r["name"]: r for r in rows}
    for d in session_dirs:
        for meta_file in sorted(Path(d).glob("*_after.json")):
            meta = json.loads(meta_file.read_text())
            r = by_name.get(meta["slot"])
            npz = meta_file.with_suffix(".npz")
            if r is None or not npz.exists():
                continue
            det = det or pick3.detector()
            scan = stack.load_scan(npz)
            yaw_tool = 0.0 if r["angle"] == 0 else 90.0
            centre = np.array([r["x"], r["y"]]) + stack.rz(yaw_tool, (s["out_mm"], s["along_mm"]))
            stones = pick3.stone_poses(det, scan)
            if not stones:
                continue
            near = min(stones, key=lambda p: math.dist(p["centre_xy_mm"], centre))
            err = np.array(near["centre_xy_mm"]) - centre
            out.append(dict(slot=r["name"], expected=centre.round(1).tolist(), camera=[round(v, 1) for v in near["centre_xy_mm"]],
                            error_mm=err.round(1).tolist(), camera_yaw=round(near["yaw_from_base_y_deg"], 1)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="learn_place", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit the bed from the taught slots, check camera photos, predict untaught slots")
    f.add_argument("--positions", type=Path, default=POSITIONS)
    f.add_argument("--plan", type=Path, default=REPO / "plan" / "paving_plan.json")
    f.add_argument("--predict", default="", help="plan laying orders to predict, e.g. 147,149,150")
    f.add_argument("--no-camera", action="store_true", help="skip measuring the 'after' photos")
    a = ap.parse_args(argv)
    store = json.loads(a.positions.read_text())
    rows = taught_slots(store)
    if len(rows) < 3:
        print(f"only {len(rows)} taught plan slots with plan coordinates in their notes: need 3 or more"); return 1
    fit = fit_bed(rows)
    print(f"bed fitted from {len(rows)} taught slots: turn {math.degrees(fit['theta']):+.2f} deg, "
          f"{'mirrored ' if fit['mirror'] else ''}plan frame")
    print(f"  used {len(fit['used'])} of {len(rows)} slots; left out (taught off the plan): "
          f"{', '.join(r['name'] for r in rows if r['name'] not in fit['used']) or 'none'}")
    for r, e, dz in zip(rows, fit["res"], fit["dz"]):
        flag = "  <-- height off, reteach" if abs(dz) >= 25 else ("  <-- position off, reteach" if e > 25 else "")
        print(f"  {r['name']:9s} plan ({r['px']:.0f}, {r['py']:.0f}) {r['angle']:2d} deg: xy residual {e:5.1f} mm, "
              f"height {dz:+6.1f} mm{flag}")
    result = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), used=fit["used"], mirror=fit["mirror"], theta_deg=math.degrees(fit["theta"]),
                  t={str(k): v.tolist() for k, v in fit["t"].items()}, z_coef=fit["z_coef"].tolist(),
                  residual_mm={r["name"]: round(float(e), 1) for r, e in zip(rows, fit["res"])},
                  height_off_mm={r["name"]: round(float(dz), 1) for r, dz in zip(rows, fit["dz"])})
    if not a.no_camera:
        sessions = sorted(OUT.glob("*")) if OUT.exists() else []
        meas = measure_after(sessions, rows, stack.site())
        result["camera_vs_taught"] = meas
        if meas:
            errs = np.array([m["error_mm"] for m in meas])
            print(f"camera vs taught on {len(meas)} laid stones: mean error {np.linalg.norm(errs, axis=1).mean():.1f} mm, "
                  f"bias ({errs[:, 0].mean():+.1f}, {errs[:, 1].mean():+.1f})")
            for m in meas:
                print(f"  {m['slot']}: camera {m['camera']} vs taught {m['expected']} -> {m['error_mm']}")
        else:
            print("no 'after' photos yet: place with --learn-place to collect them")
    if a.predict:
        stones = plan_stones(a.plan)
        result["predicted"] = {}
        for o in (int(v) for v in a.predict.split(",") if v.strip()):
            st = stones.get(o)
            if st is None:
                print(f"  plan stone {o}: not in the plan"); continue
            p = predict(fit, rows, st["x_mm"], st["y_mm"], int(st.get("angle_deg", 0)))
            result["predicted"][o] = dict(x=p.x, y=p.y, z=p.z, q=list(p.q), conf=list(p.conf))
            print(f"  plan stone {o} ({st['x_mm']:.0f}, {st['y_mm']:.0f}, {st.get('angle_deg', 0)} deg): tool "
                  f"({p.x:.0f}, {p.y:.0f}, {p.z:.0f})")
    BED_FILE.parent.mkdir(parents=True, exist_ok=True)
    BED_FILE.write_text(json.dumps(result, indent=1))
    print(f"saved {BED_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
