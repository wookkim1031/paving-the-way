"""Hand-eye calibration of the wrist ifm O3R 2D head on the GoFa with a printed ChArUco board.

    python scripts/handeye.py check              grab one image at the current pose, report whether the board is found
    python scripts/handeye.py collect            move to ~24 poses around the current one, save image + tool0 pose each
    python scripts/handeye.py solve              fisheye intrinsics from the images, then camera -> tool0

Run with the project's .venv python (ifm3dpy, opencv). Robot in AUTO, motors on; `collect` starts PavingMain
itself (program pointer reset first). Board flat and still, in view at the start pose.
The camera's own lens model is estimated from the same images (cv2.fisheye), so no ifm intrinsics are needed.
Result: calibration/handeye.json with T_tool0_cam (camera pose in the tool0 frame, metres).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data" / "handeye"
BOARDS = json.loads((ROOT / "calibration" / "charuco_boards.json").read_text())
CAM_IP = "192.168.0.69"
PORT_2D = os.environ.get("PAVING_CAM_PORT_2D", "port4")  # wrist head on camera-box socket 4 since 29 Nov


# ---------------------------------------------------------------- maths
def quat_to_R(q):
    """ABB quaternion (w, x, y, z) -> rotation matrix."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    x = math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    return np.array([(R[2, 1] - R[1, 2]) / (4 * x), x, (R[0, 1] + R[1, 0]) / (4 * x), (R[0, 2] + R[2, 0]) / (4 * x)])


def rot(axis, deg):
    v = np.array(axis, float) / np.linalg.norm(axis) * math.radians(deg)
    return cv2.Rodrigues(v)[0]


def board_for(spec):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dictionary"]))
    return cv2.aruco.CharucoBoard((spec["squares_x"], spec["squares_y"]), spec["square_mm"] / 1000,
                                  spec["marker_mm"] / 1000, d)


def detect(gray):
    """Tries every printed board; returns (name, board, corners Nx2, ids N) of the best match or None."""
    best = None
    for name, spec in BOARDS.items():
        board = board_for(spec)
        corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
        n = 0 if ids is None else len(ids)
        if n >= 8 and (best is None or n > len(best[3])):
            best = (name, board, corners.reshape(-1, 2), ids.ravel())
    return best


# ---------------------------------------------------------------- camera / robot
def grab_2d():
    from ifm3dpy.device import O3R
    from ifm3dpy.framegrabber import FrameGrabber, buffer_id
    o3r = O3R(CAM_IP)
    fg = FrameGrabber(o3r, pcic_port=o3r.port(PORT_2D).pcic_port)
    fg.start([buffer_id.JPEG_IMAGE])
    try:
        for _ in range(3):  # take the third frame: the first may be from before the robot stopped
            ok, frame = fg.wait_for_frame().wait_for(3000)
            if not ok:
                raise RuntimeError("no 2D frame from the camera")
        return cv2.imdecode(np.asarray(frame.get_buffer(buffer_id.JPEG_IMAGE), dtype=np.uint8), cv2.IMREAD_COLOR)
    finally:
        fg.stop()


def pose_record(robot):
    p = robot.pose()
    return {"xyz_mm": [p.x, p.y, p.z], "q_wxyz": list(p.q), "conf": list(p.conf), "joints": robot.joints()}


# ---------------------------------------------------------------- commands
def cmd_check(_a):
    from paving.robot import connect
    img = grab_2d()
    DATA.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(DATA / "check.jpg"), img)
    found = detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    r = connect()
    rec = pose_record(r)
    r.close()
    print(f"image {img.shape[1]}x{img.shape[0]} saved to {DATA / 'check.jpg'}")
    print("tool0:", [round(v, 1) for v in rec["xyz_mm"]])
    if found:
        name, _, corners, ids = found
        c = corners.mean(axis=0)
        print(f"board {name} found: {len(ids)} corners, centre at pixel ({c[0]:.0f}, {c[1]:.0f}) of 1280x800")
    else:
        print("board NOT found - move the arm or the board so the whole board is in view")


def fk(kin, joints_deg):
    """tool0 pose (R, t in mm) from joint angles, using the URDF chain."""
    from paving.robot.kinematics import _rot
    T = np.eye(4)
    angles = iter(joints_deg)
    for fixed, axis in kin.links:
        T = T @ fixed
        if axis is not None:
            A = np.eye(4)
            A[:3, :3] = _rot(axis, math.radians(next(angles)))
            T = T @ A
    return T[:3, :3], T[:3, 3] * 1000.0


def rotvec(R):
    """Rotation vector of R (rad), also exact for tiny angles (cv2.Rodrigues rounds those to zero)."""
    w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s, c = np.linalg.norm(w), (np.trace(R) - 1) / 2
    ang = math.atan2(s, c)
    return w if s < 1e-12 else w / s * ang


def ik(kin, R_goal, t_goal, joints_deg, iters=100):
    """Damped least squares from the current joints: the joints a straight MoveL ends in (same wrist branch)."""
    q = np.radians(np.array(joints_deg, float))
    for _ in range(iters):
        R, t = fk(kin, np.degrees(q))
        e_pos = (t_goal - t) / 1000.0
        e_rot = rotvec(R_goal @ R.T)
        if np.linalg.norm(e_pos) < 1e-4 and np.linalg.norm(e_rot) < 1e-4:
            return np.degrees(q)
        J = np.zeros((6, 6))
        for k in range(6):
            dq = np.zeros(6)
            dq[k] = 1e-6
            R2, t2 = fk(kin, np.degrees(q + dq))
            J[:3, k] = (t2 - t) / 1000.0 / 1e-6
            J[3:, k] = rotvec(R2 @ R.T) / 1e-6
        q += J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), np.concatenate([e_pos, e_rot]))
    return None


def make_poses(start_R, start_t, n_target=24, seed=1, start_joints=None, j4_margin=1.0):
    """Small translations and rotations about tool0, varied over all three axes. With start_joints, keeps only
    poses whose joint solution (same wrist branch, no flip) stays clear of every joint limit, so axis 4 never
    runs into its +-180 deg stop and the tool cables are never wound up."""
    rng = np.random.default_rng(seed)
    kin = None
    if start_joints is not None:
        from paving.robot.kinematics import GofaKinematics
        kin = GofaKinematics()
    poses, tries = [], 0
    while len(poses) < n_target and tries < 40 * n_target:
        tries += 1
        axis = rng.normal(size=3)
        ang = rng.uniform(10, 22) * (1 if tries % 2 else -1)
        R, t = start_R @ rot(axis, ang), start_t + rng.uniform(-80, 80, size=3)
        if kin is not None:
            q = ik(kin, R, t, start_joints)
            if q is None or any(not lo + j4_margin <= v <= hi - j4_margin for v, (lo, hi) in zip(q, kin.limits_deg)):
                continue
            if abs(q[3] - start_joints[3]) > 60 or abs(q[5] - start_joints[5]) > 90:  # keep the wrist cables calm
                continue
        poses.append((R, t))
    return poses


def make_level_poses(start_R, start_t, start_joints, n_target=20, seed=3):
    """Poses with the wrist kept level: only shifts and a turn about the vertical (base z). The camera head
    gives way when the wrist tilts (28 Nov: tilt of 15 deg arrived as 6 deg at the camera), but turning about
    the vertical and shifting arrive 1:1, and this is also how the arm looks at the stones while working."""
    from paving.robot.kinematics import GofaKinematics
    kin, rng, poses, tries = GofaKinematics(), np.random.default_rng(seed), [], 0
    while len(poses) < n_target and tries < 60 * n_target:
        tries += 1
        R = rot([0, 0, 1], rng.uniform(-25, 25)) @ start_R            # about base z, not about a tool axis
        t = start_t + np.array([rng.uniform(-110, 110), rng.uniform(-110, 110), rng.uniform(-70, 60)])
        q = ik(kin, R, t, start_joints)
        if q is None or any(not lo + 1.0 <= v <= hi - 1.0 for v, (lo, hi) in zip(q, kin.limits_deg)):
            continue
        if abs(q[3] - start_joints[3]) > 20 or abs(q[5] - start_joints[5]) > 40:
            continue
        poses.append((R, t))
    return poses


def cmd_collect(a):
    from paving.robot import Pose, RobotError, connect
    robot = connect()
    st = robot.state()
    if st.op_mode != "AUTO" or st.ctrl_state != "motoron":
        raise SystemExit(f"robot is {st.ctrl_state}, mode {st.op_mode}: needs AUTO and motors on")
    if not st.rapid_running:
        robot.pp_to_routine("PavingMain", "PavingServer")
        robot.start_program()
        time.sleep(2)
    # never flip the wrist: that winds the tool cables around axis 4 (happened on 28 Nov)
    start = pose_record(robot)
    R0, t0 = quat_to_R(np.array(start["q_wxyz"])), np.array(start["xyz_mm"])
    out = DATA / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    (out / "start.json").write_text(json.dumps(start, indent=2))
    extra = (make_level_poses(R0, t0, start["joints"], a.poses) if a.level
             else make_poses(R0, t0, a.poses, start_joints=start["joints"]))
    print(f"{len(extra)} poses planned that keep every joint clear of its limit")
    samples, poses = [], [(R0, t0)] + extra
    try:
        for i, (R, t) in enumerate(poses):
            if i:
                target = Pose(*t, tuple(R_to_quat(R)), tuple(start["conf"]))
                try:
                    robot.move(target, speed=a.speed, linear=True, timeout=60)
                except RobotError as e:
                    print(f"pose {i:2d}: skipped ({e})")
                    continue
            time.sleep(0.8)
            img = grab_2d()
            rec = pose_record(robot)
            f = out / f"{i:02d}.jpg"
            cv2.imwrite(str(f), img)
            found = detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            rec.update(image=f.name, corners=0 if not found else len(found[3]))
            samples.append(rec)
            print(f"pose {i:2d}: board corners {rec['corners']:3d}  tool0 {[round(v) for v in rec['xyz_mm']]}")
    finally:
        (out / "samples.json").write_text(json.dumps(samples, indent=2))
        try:
            print("back to the start pose")
            robot.move(Pose(*t0, tuple(start["q_wxyz"]), tuple(start["conf"])), speed=a.speed, linear=True, timeout=60)
            time.sleep(0.8)
            end = grab_2d()
            cv2.imwrite(str(out / "end.jpg"), end)
            # rigidity check: same pose as photo 00, so the board must sit on the same pixels
            f0, f1 = detect(cv2.imread(str(out / "00.jpg"), cv2.IMREAD_GRAYSCALE)), detect(cv2.cvtColor(end, cv2.COLOR_BGR2GRAY))
            if f0 and f1:
                c0, c1 = dict(zip(f0[3].tolist(), f0[2].tolist())), dict(zip(f1[3].tolist(), f1[2].tolist()))
                common = sorted(set(c0) & set(c1))
                d = np.array([np.subtract(c1[k], c0[k]) for k in common])
                shift = float(np.abs(d).max()) if len(d) else float("nan")
                print(f"rigidity check: board moved {shift:.1f} px between the first and the last photo at the start pose"
                      + ("  <-- camera or board moved, results unreliable" if shift > 3 else "  (ok)"))
        except Exception as e:
            print("return failed:", e)
        robot.close()
    print(f"saved {len(samples)} samples in {out}")


def refine(views_A, views_obj, views_px, K, D, X0, Y0, fit_lens=True):
    """Joint fit of camera-in-tool0 X and board-in-base Y (and the lens) to all corner pixels at once.
    Robust to the per-photo pose ambiguity of a small, far board. Returns X, Y, K, D, rms px."""
    from scipy.optimize import least_squares

    def T(rv, t):
        M = np.eye(4); M[:3, :3] = cv2.Rodrigues(np.asarray(rv, float))[0]; M[:3, 3] = t
        return M

    def unpack(p):
        X, Y = T(p[0:3], p[3:6]), T(p[6:9], p[9:12])
        if fit_lens:
            Kp = np.array([[p[12], 0, p[14]], [0, p[13], p[15]], [0, 0, 1]]); Dp = p[16:20].reshape(4, 1)
        else:
            Kp, Dp = K, D
        return X, Y, Kp, Dp

    def resid(p):
        X, Y, Kp, Dp = unpack(p)
        out = []
        for A, obj, px in zip(views_A, views_obj, views_px):
            C = np.linalg.inv(X) @ np.linalg.inv(A) @ Y  # board in camera
            proj, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), cv2.Rodrigues(C[:3, :3])[0], C[:3, 3], Kp, Dp)
            out.append((proj.reshape(-1, 2) - px).ravel())
        return np.concatenate(out)

    p0 = np.concatenate([cv2.Rodrigues(X0[:3, :3])[0].ravel(), X0[:3, 3], cv2.Rodrigues(Y0[:3, :3])[0].ravel(), Y0[:3, 3]])
    if fit_lens:
        p0 = np.concatenate([p0, [K[0, 0], K[1, 1], K[0, 2], K[1, 2]], D.ravel()])
    r = least_squares(resid, p0, loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=400)
    X, Y, Kp, Dp = unpack(r.x)
    e = resid(r.x).reshape(-1, 2)
    return X, Y, Kp, Dp, float(np.sqrt(np.mean(np.sum(e ** 2, axis=1)))), float(np.median(np.linalg.norm(e, axis=1)))


def cmd_solve(a):
    run = Path(a.run) if a.run else sorted(p for p in DATA.iterdir() if p.is_dir())[-1]
    samples = json.loads((run / "samples.json").read_text())
    views = []
    for s in samples:
        gray = cv2.imread(str(run / s["image"]), cv2.IMREAD_GRAYSCALE)
        found = detect(gray)
        if found:
            name, board, corners, ids = found
            obj = board.getChessboardCorners()[ids].astype(np.float64)
            views.append((s, obj, corners.astype(np.float64), name))
    size = gray.shape[::-1]
    print(f"{len(views)} of {len(samples)} images show the board ({views[0][3] if views else '-'})")
    if len(views) < 8:
        raise SystemExit("too few views: need at least 8")

    # 1) fisheye intrinsics from the same views
    obj_pts = [v[1].reshape(-1, 1, 3) for v in views]
    img_pts = [v[2].reshape(-1, 1, 2) for v in views]
    factory = ROOT / "calibration" / "o3r_port0_rgb_info.json"
    if factory.exists():  # ifm factory model 2 (fisheye) = OpenCV fisheye: fx fy mx my alpha k1 k2 k3 k4 theta_max
        fp = json.loads(factory.read_text())["intrinsic"]["parameters"]
        K = np.array([[fp[0], 0, fp[2]], [0, fp[1], fp[3]], [0, 0, 1]]); D = np.array(fp[5:9], float).reshape(4, 1)
        rms = float("nan")
        print(f"lens: ifm factory calibration  fx {K[0, 0]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f}  k {D.ravel().round(5)}")
    else:
        K, D = np.eye(3), np.zeros((4, 1))
        flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
        rms, K, D, _, _ = cv2.fisheye.calibrate(obj_pts, img_pts, size, K, D, flags=flags,
                                                criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9))
        print(f"lens: rms {rms:.3f} px  fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f}  k {D.ravel().round(4)}")

    # 2) board pose in each image
    Rg, tg, Rt, tt, errs, kept = [], [], [], [], [], []
    for s, obj, corners, _ in views:
        und = cv2.fisheye.undistortPoints(corners.reshape(-1, 1, 2), K, D)
        ok, rvec, tvec = cv2.solvePnP(obj, und, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        proj, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rvec, tvec, K, D)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - corners) ** 2, axis=1))))
        if err > a.max_px:
            print(f"  {s['image']}: reprojection {err:.2f} px - dropped")
            continue
        Rg.append(quat_to_R(np.array(s["q_wxyz"])))
        tg.append(np.array(s["xyz_mm"]) / 1000)
        Rt.append(cv2.Rodrigues(rvec)[0])
        tt.append(tvec.ravel())
        errs.append(err)
        kept.append(s["image"])
    print(f"{len(kept)} views used, reprojection median {np.median(errs):.2f} px")

    # 3) hand-eye: camera in tool0
    results = {}
    for name, method in (("park", cv2.CALIB_HAND_EYE_PARK), ("tsai", cv2.CALIB_HAND_EYE_TSAI),
                         ("daniilidis", cv2.CALIB_HAND_EYE_DANIILIDIS)):
        R, t = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=method)
        # consistency: board pose in base from every view should be the same
        board_t = [Rg_i @ (R @ tt_i + t.ravel()) + tg_i for Rg_i, tg_i, tt_i in zip(Rg, tg, tt)]
        spread = np.linalg.norm(np.array(board_t) - np.mean(board_t, axis=0), axis=1)
        results[name] = (R, t.ravel(), float(np.sqrt(np.mean(spread ** 2))) * 1000)
        print(f"{name:11s} camera in tool0: t = {np.round(t.ravel() * 1000, 1)} mm  "
              f"board-in-base scatter rms {results[name][2]:.1f} mm")
    best = min(results, key=lambda k: results[k][2])
    R, t, scatter = results[best]

    # 4) joint refinement on all corner pixels (fixes per-photo pose ambiguity), from every start
    def H(R_, t_):
        M = np.eye(4); M[:3, :3] = R_; M[:3, 3] = t_
        return M
    A = [H(r_, t_) for r_, t_ in zip(Rg, tg)]
    used = [v for v in views if v[0]["image"] in kept]
    fits = []
    for name, (R0_, t0_, _) in results.items():
        X0 = H(R0_, t0_)
        Y0 = A[0] @ X0 @ H(Rt[0], tt[0])
        try:
            fits.append((name,) + refine(A, [v[1] for v in used], [v[2] for v in used], K, D, X0, Y0, fit_lens=False))
        except ImportError:
            print("scipy missing: no joint refinement")
            break
    if fits:
        name, X, Y, K2, D2, rms_px, med_px = min(fits, key=lambda f: f[5])
        board_t = [(Ai @ X @ H(Rt_i, tt_i))[:3, 3] for Ai, Rt_i, tt_i in zip(A, Rt, tt)]
        print(f"joint fit (start {name}): reprojection rms {rms_px:.2f} px, median {med_px:.2f} px; "
              f"camera in tool0 t = {np.round(X[:3, 3] * 1000, 1)} mm; board in base {np.round(Y[:3, 3] * 1000, 1)} mm")
        for f in fits:
            print(f"   start {f[0]:11s}: median {f[6]:.2f} px, t = {np.round(f[1][:3, 3] * 1000, 1)} mm")
        best, R, t, scatter, K, D = f"joint({name})", X[:3, :3], X[:3, 3], med_px, K2, D2
    out = {"method": best, "T_tool0_cam": {"R": R.tolist(), "t_m": t.tolist(), "q_wxyz": R_to_quat(R).tolist()},
           "quality": scatter, "views": kept, "run": run.name,
           "lens_fisheye": {"K": K.tolist(), "D": D.ravel().tolist(), "rms_px": rms, "image_size": list(size)}}
    (ROOT / "calibration" / "handeye.json").write_text(json.dumps(out, indent=2))
    print(f"saved calibration/handeye.json ({best}, quality {scatter:.2f})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    c = sub.add_parser("collect")
    c.add_argument("--poses", type=int, default=24)
    c.add_argument("--speed", type=float, default=30.0)
    c.add_argument("--level", action="store_true", help="keep the wrist level: shifts and turns about the vertical only")
    s = sub.add_parser("solve")
    s.add_argument("--run", default=None)
    s.add_argument("--max-px", type=float, default=2.0)
    a = ap.parse_args()
    {"check": cmd_check, "collect": cmd_collect, "solve": cmd_solve}[a.cmd](a)


if __name__ == "__main__":
    main()
