"""Save a camera shot together with the robot's pose at that moment, so every picture can be traced back.

    python3 scripts/paving.py capture --label stack_far            one shot: wrist camera + robot pose
    python3 scripts/paving.py capture -i                            interactive: Enter = shot, type a label first
    python3 scripts/paving.py capture --camera none --label phone   pose only (e.g. while taking a phone photo)
    python3 scripts/paving.py capture -w                            automatic: shoot each time the arm stops
    python3 scripts/paving.py capture --fake --camera none -i       try it without robot or camera

Every shot goes to <data>/captures/<session>/<HHMMSS>_<label>/:
    meta.json            robot pose before and after the shot, joints, state, run speed, time, label, note,
                         camera files, which hand-eye calibration was current
    <port>_<part>_*.jpg/.npy   camera frames (O3R: colour jpg, distance and xyz .npy, coloured depth png)
and one line per shot is appended to <session>/index.jsonl.

Read-only: it never moves the robot or switches the vacuum. The robot pose is read twice, before and after the
camera grab; "moved_during_shot_mm" in meta.json says if the arm moved while the frames were taken.
"""
import argparse
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .config import DATA, REPO, WRIST_SAVED_NAMES
from .robot import connect

CAPTURES = DATA / "captures"
HANDEYE_CANDIDATES = [DATA / "site" / "handeye.json", REPO / "calibration/handeye.json"]


def robot_snapshot(robot) -> dict:
    """Everything we can read from the robot without commanding it. Missing pieces are recorded as errors."""
    snap = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "t_unix": round(time.time(), 3)}
    for key, fn in (("pose", lambda: asdict(robot.pose())), ("joints_deg", robot.joints),
                    ("state", lambda: asdict(robot.state()))):
        try:
            snap[key] = fn()
        except Exception as e:  # a failed read must not lose the picture
            snap[key] = None
            snap.setdefault("errors", {})[key] = f"{type(e).__name__}: {e}"
    if hasattr(robot, "speed_ratio"):
        try:
            snap["run_speed_percent"] = robot.speed_ratio()
        except Exception:
            pass
    return snap


def _moved_mm(a: dict | None, b: dict | None):
    if not a or not b or not a.get("pose") or not b.get("pose"):
        return None
    pa, pb = a["pose"], b["pose"]
    return round(math.dist((pa["x"], pa["y"], pa["z"]), (pb["x"], pb["y"], pb["z"])), 2)


def handeye_info() -> dict | None:
    for path in HANDEYE_CANDIDATES:
        if path.is_file():
            data = path.read_bytes()
            return {"path": str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path),
                    "sha1": hashlib.sha1(data).hexdigest()[:12],
                    "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(path.stat().st_mtime))}
    return None


def grab_o3r(out: Path, ip: str, wrist_only: bool = False) -> list:
    """All O3R heads on the vision box: 2D colour jpg, 3D distance + xyz arrays and a coloured depth png."""
    import cv2
    import numpy as np
    from ifm3dpy.device import O3R
    from ifm3dpy.framegrabber import FrameGrabber, buffer_id

    def grab(o3r, port, buffers, timeout_ms=3000):
        fg = FrameGrabber(o3r, pcic_port=o3r.port(port).pcic_port)
        fg.start(buffers)
        ok, frame = fg.wait_for_frame().wait_for(timeout_ms)
        fg.stop()
        return frame if ok else None

    files = []
    o3r = O3R(ip)
    for name, p in sorted(o3r.get().get("ports", {}).items()):
        if wrist_only and name not in WRIST_SAVED_NAMES:
            continue
        info = p.get("info", {})
        kind, part = info.get("features", {}).get("type"), info.get("partNumber", "?")
        # the wrist head is saved as port0/port2 whatever socket it sits in; another head on those sockets is renamed
        saved = WRIST_SAVED_NAMES.get(name) or (f"other_{name}" if name in WRIST_SAVED_NAMES.values() else name)
        stem = f"{saved}_{part}"
        if kind == "3D":
            f = grab(o3r, name, [buffer_id.RADIAL_DISTANCE_IMAGE, buffer_id.XYZ])
            if f is None:
                continue
            dist = np.asarray(f.get_buffer(buffer_id.RADIAL_DISTANCE_IMAGE), dtype=np.float32)
            np.save(out / f"{stem}_distance.npy", dist)
            np.save(out / f"{stem}_xyz.npy", np.asarray(f.get_buffer(buffer_id.XYZ), dtype=np.float32))
            valid = dist > 0
            if valid.any():
                lo, hi = np.percentile(dist[valid], 2), np.percentile(dist[valid], 98)
                img = cv2.applyColorMap(((np.clip(dist, lo, hi) - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8),
                                        cv2.COLORMAP_TURBO)
                img[~valid] = 0
                cv2.imwrite(str(out / f"{stem}_depth.png"), img)
            files += [f"{stem}_distance.npy", f"{stem}_xyz.npy", f"{stem}_depth.png"]
        elif kind == "2D":
            f = grab(o3r, name, [buffer_id.JPEG_IMAGE])
            if f is None:
                continue
            (out / f"{stem}_rgb.jpg").write_bytes(bytes(np.asarray(f.get_buffer(buffer_id.JPEG_IMAGE), dtype=np.uint8)))
            files.append(f"{stem}_rgb.jpg")
    return [x for x in files if (out / x).exists()]


def safe_label(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", label.strip()).strip("_")[:40] or "shot"


def capture(robot, session_dir: Path, label: str = "shot", note: str = "", grabber=None) -> Path:
    """One shot: pose before, camera frames, pose after, meta.json and an index line. Returns the shot folder."""
    session_dir.mkdir(parents=True, exist_ok=True)
    shot = session_dir / f"{time.strftime('%H%M%S')}_{safe_label(label)}"
    n = 2
    while shot.exists():
        shot = session_dir / f"{time.strftime('%H%M%S')}_{safe_label(label)}_{n}"
        n += 1
    shot.mkdir()
    before = robot_snapshot(robot)
    files, cam_error = [], None
    if grabber is not None:
        try:
            files = grabber(shot)
        except Exception as e:
            cam_error = f"{type(e).__name__}: {e}"
    after = robot_snapshot(robot)
    meta = {"label": label, "note": note, "shot": shot.name, "robot_before": before, "robot_after": after,
            "moved_during_shot_mm": _moved_mm(before, after), "camera_files": files, "camera_error": cam_error,
            "handeye": handeye_info()}
    (shot / "meta.json").write_text(json.dumps(meta, indent=1))
    pose = before.get("pose") or {}
    line = {"shot": shot.name, "time": before["time"], "label": label, "note": note,
            "xyz": [round(pose[k], 1) for k in ("x", "y", "z")] if pose else None,
            "files": len(files), "camera_error": cam_error, "moved_mm": meta["moved_during_shot_mm"]}
    with (session_dir / "index.jsonl").open("a") as f:
        f.write(json.dumps(line) + "\n")
    return shot


def watch(robot, session_dir: Path, grabber=None, period: float = 0.5, still_mm: float = 1.0,
          settle_s: float = 1.0, min_travel_mm: float = 20.0, every_s: float = 0.0, note: str = "",
          sleep=time.sleep, clock=time.time, max_polls: int | None = None, report=None) -> int:
    """Poll the arm and shoot by itself. Returns the number of shots.

    - every poll appends {t, x, y, z, q} to <session>/track.jsonl (continuous pose track for the videos)
    - a shot when the arm comes to rest after a move: it travelled >= min_travel_mm since the last rest,
      then stayed within still_mm for settle_s (= look poses, set-down, pick height, return)
    - optionally a shot every every_s seconds regardless (0 = off)
    - one shot at the start, labelled 'auto_start'
    Read-only, like capture(). Stops on Ctrl-C."""
    session_dir.mkdir(parents=True, exist_ok=True)
    report = report or (lambda shot: None)
    track = (session_dir / "track.jsonl").open("a")
    shots, polls = 0, 0

    def shoot(label):
        nonlocal shots
        shots += 1
        report(capture(robot, session_dir, label, note, grabber))

    try:
        shoot("auto_start")
        last = robot.pose()
        rest_at = (last.x, last.y, last.z)
        still_since, last_timed = clock(), clock()
        travelled, rested = 0.0, True
        while max_polls is None or polls < max_polls:
            sleep(period)
            polls += 1
            try:
                p = robot.pose()
            except Exception as e:  # keep watching through a dropped read
                track.write(json.dumps({"t": round(clock(), 3), "error": str(e)}) + "\n")
                continue
            now = clock()
            track.write(json.dumps({"t": round(now, 3), "x": round(p.x, 2), "y": round(p.y, 2), "z": round(p.z, 2),
                                    "q": [round(v, 5) for v in p.q]}) + "\n")
            track.flush()
            step = math.dist((p.x, p.y, p.z), (last.x, last.y, last.z))
            last = p
            if step > still_mm:
                still_since, rested = now, False
                travelled = max(travelled, math.dist((p.x, p.y, p.z), rest_at))
            elif not rested and now - still_since >= settle_s:
                rested = True
                if travelled >= min_travel_mm:
                    shoot(f"auto_rest_z{p.z:.0f}")
                    last_timed = now
                rest_at, travelled = (p.x, p.y, p.z), 0.0
            if every_s > 0 and now - last_timed >= every_s:
                shoot("auto_timed")
                last_timed = now
    except KeyboardInterrupt:
        pass
    finally:
        track.close()
    return shots


def _report(shot: Path) -> None:
    meta = json.loads((shot / "meta.json").read_text())
    p = (meta["robot_before"] or {}).get("pose")
    where = f"x={p['x']:.1f} y={p['y']:.1f} z={p['z']:.1f}" if p else "pose UNKNOWN"
    cam = meta["camera_error"] or f"{len(meta['camera_files'])} camera files"
    moved = meta["moved_during_shot_mm"]
    warn = f"  !! arm moved {moved} mm during the shot" if moved and moved > 1.0 else ""
    print(f"saved {shot.name}: {where}, {cam}{warn}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="paving capture", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="shot", help="short name for this shot, e.g. stack_far, bed_after_3")
    ap.add_argument("--note", default="", help="free text stored in meta.json")
    ap.add_argument("-i", "--interactive", action="store_true",
                    help="keep running: type a label (optional) and Enter for each shot, q to quit")
    ap.add_argument("--camera", choices=["o3r", "wrist", "none"], default="o3r", help="wrist = O3R222 RGB and depth only, none = robot pose only")
    ap.add_argument("--ip", default="192.168.0.69", help="O3R vision box")
    ap.add_argument("--session", default=time.strftime("%Y%m%d"), help="folder name under data/captures")
    ap.add_argument("--fake", action="store_true", help="fake robot (no hardware)")
    ap.add_argument("-w", "--watch", action="store_true",
                    help="automatic: track the pose and shoot whenever the arm comes to rest after a move")
    ap.add_argument("--period", type=float, default=0.5, help="watch: seconds between pose reads")
    ap.add_argument("--settle", type=float, default=1.0, help="watch: seconds still before a shot")
    ap.add_argument("--min-travel", type=float, default=20.0, help="watch: mm moved since the last rest to shoot")
    ap.add_argument("--every", type=float, default=0.0, help="watch: also shoot every N seconds (0 = off)")
    a = ap.parse_args(argv)

    grabber = None if a.camera == "none" else lambda out: grab_o3r(out, a.ip, wrist_only=a.camera == "wrist")
    session_dir = CAPTURES / a.session
    robot = connect(fake=a.fake)
    try:
        if a.watch:
            print(f"watching into {session_dir} (pose track in track.jsonl); Ctrl-C to stop")
            n = watch(robot, session_dir, grabber, a.period, settle_s=a.settle, min_travel_mm=a.min_travel,
                      every_s=a.every, note=a.note, report=_report)
            print(f"stopped, {n} shots")
            return 0
        if not a.interactive:
            _report(capture(robot, session_dir, a.label, a.note, grabber))
            return 0
        print(f"capturing into {session_dir}. Type a label and Enter for a shot (empty = '{a.label}'), "
              "'label | note' to add a note, q to quit.")
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            if line.lower() in ("q", "quit", "exit"):
                break
            label, _, note = line.partition("|")
            _report(capture(robot, session_dir, label.strip() or a.label, note.strip() or a.note, grabber))
        return 0
    finally:
        robot.close()


if __name__ == "__main__":
    sys.exit(main())
