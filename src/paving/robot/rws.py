"""ABB OmniCore (RobotWare 7) over Robot Web Services 2.0, driving the PavingServer RAPID module.

Reading needs only the login. Writing RAPID variables needs edit rights ("mastership"): in manual mode
the FlexPendant must grant them, in automatic mode the controller hands them out directly.
"""
from __future__ import annotations

import subprocess
import time
from contextlib import contextmanager

import requests
import urllib3
from requests.adapters import HTTPAdapter

from .base import Pose, RobotError, RobotState, normalize_move_speed

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)  # the controller uses a self-signed certificate

ACCEPT = "application/hal+json;v=2.0"
FORM = "application/x-www-form-urlencoded;v=2.0"


def local_ip_in_subnet(host: str) -> str | None:
    """This computer's address in the same /24 as host, if it has one (Linux `ip`)."""
    prefix = host.rsplit(".", 1)[0] + "."
    try:
        out = subprocess.run(["ip", "-4", "-o", "addr"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for token in out.split():
        if token.startswith(prefix) and "/" in token:
            return token.split("/")[0]
    return None


class SourceAddressAdapter(HTTPAdapter):
    """Sends from a fixed local address. Needed when one network adapter carries several subnets
    (robot, camera box): the system may otherwise pick the wrong source address and get no reply."""

    def __init__(self, source_ip: str):
        self.source_ip = source_ip
        super().__init__()

    def init_poolmanager(self, *args, **kwargs):
        kwargs["source_address"] = (self.source_ip, 0)
        super().init_poolmanager(*args, **kwargs)


class RWSClient:
    """Thin HTTP layer: login, session cookie, JSON parsing, error messages."""

    def __init__(self, host: str, user: str, password: str, timeout: float = 5.0, source_ip: str | None = None):
        self.base = f"https://{host}"
        self.timeout = timeout
        self.s = requests.Session()
        source_ip = source_ip or local_ip_in_subnet(host)
        if source_ip:
            self.s.mount("https://", SourceAddressAdapter(source_ip))
        self.s.auth = (user, password)
        self.s.verify = False
        self.s.headers["Accept"] = ACCEPT

    def get(self, path: str) -> dict:
        r = self.s.get(self.base + path, timeout=self.timeout)
        return self._check(r, path)

    def post(self, path: str, data: dict | None = None) -> dict:
        r = self.s.post(self.base + path, data=data or {}, headers={"Content-Type": FORM}, timeout=self.timeout)
        return self._check(r, path)

    @staticmethod
    def _check(r: requests.Response, path: str) -> dict:
        if r.status_code >= 400:
            try:
                msg = r.json()["status"]["msg"]
            except Exception:
                msg = r.text[:200]
            raise RobotError(f"{path}: HTTP {r.status_code} {msg}")
        return r.json() if r.content else {}

    @staticmethod
    def first_state(d: dict) -> dict:
        items = d.get("state") or d.get("_embedded", {}).get("resources") or [{}]
        return items[0]

    def logout(self) -> None:
        try:
            self.s.get(self.base + "/logout", timeout=self.timeout)
        except requests.RequestException:
            pass

    @contextmanager
    def edit_rights(self):
        self.post("/rw/mastership/edit/request")
        try:
            yield
        finally:
            # a failed release must not hide a command that was already started: the caller still has to
            # wait for it and supervise it
            try:
                self.post("/rw/mastership/edit/release")
            except (RobotError, requests.RequestException):
                pass


class ABBRobot:
    """The real GoFa. Commands go through the PavingServer module running in task T_ROB1."""

    def __init__(self, host: str, user: str, password: str, task: str = "T_ROB1", module: str = "PavingServer",
                 source_ip: str | None = None):
        self.rws = RWSClient(host, user, password, source_ip=source_ip)
        self.sym = f"/rw/rapid/symbol/RAPID/{task}/{module}"

    # ---- reading
    def state(self) -> RobotState:
        ctrl = self.rws.first_state(self.rws.get("/rw/panel/ctrl-state"))["ctrlstate"]
        mode = self.rws.first_state(self.rws.get("/rw/panel/opmode"))["opmode"]
        exe = self.rws.first_state(self.rws.get("/rw/rapid/execution"))["ctrlexecstate"]
        return RobotState(ctrl_state=ctrl, op_mode=mode, rapid_running=(exe == "running"))

    def pose(self) -> Pose:
        # always the frame PavingServer moves in, whatever the FlexPendant's jog settings say
        t = self.rws.first_state(self.rws.get(
            "/rw/motionsystem/mechunits/ROB_1/robtarget?tool=tool0&wobj=wobj0&coordinate=Base"))
        f = lambda k: float(t[k])
        return Pose(f("x"), f("y"), f("z"), (f("q1"), f("q2"), f("q3"), f("q4")),
                    (int(f("cf1")), int(f("cf4")), int(f("cf6")), int(f("cfx"))))

    def joints(self) -> list:
        """Joint angles 1..6 in degrees."""
        j = self.rws.first_state(self.rws.get("/rw/motionsystem/mechunits/ROB_1/jointtarget"))
        return [float(j[f"rax_{i}"]) for i in range(1, 7)]

    def read(self, name: str) -> str:
        return self.rws.first_state(self.rws.get(f"{self.sym}/{name}/data"))["value"]

    # ---- commands
    def move(self, target: Pose, speed: float = 50.0, linear: bool = True, timeout: float = 60.0) -> None:
        """timeout is a minimum: a long or slow move (low FlexPendant run speed) gets as long as it needs."""
        speed = normalize_move_speed(speed)
        here = self.pose()
        dist = ((target.x - here.x) ** 2 + (target.y - here.y) ** 2 + (target.z - here.z) ** 2) ** 0.5
        timeout = max(timeout, self._expected_s(dist, speed))
        self._command(2 if linear else 1, timeout, cmd_target=to_robtarget(target), cmd_speed=f"{speed:g}")

    def move_joints(self, joints_deg: list, speed: float = 50.0, timeout: float = 90.0) -> None:
        """Move to joint angles (degrees) at the requested TCP speed in mm/s."""
        speed = normalize_move_speed(speed)
        j = ",".join(f"{a:.3f}" for a in joints_deg)
        self._command(5, timeout, cmd_joints=f"[[{j}],[9E+09,9E+09,9E+09,9E+09,9E+09,9E+09]]", cmd_speed=f"{speed:g}")

    def turn_joint1(self, delta_deg: float, speed: float = 200.0) -> None:
        """Carry by turning joint 1 only (user rule, 28 Nov): every other joint stays exactly where it is."""
        j = self.joints()
        if not -260.0 <= j[0] + delta_deg <= 260.0:
            raise ValueError(f"joint 1 would reach {j[0] + delta_deg:.1f} deg")
        self.move_joints([j[0] + delta_deg] + j[1:], speed=speed)

    def vacuum(self, on: bool) -> None:
        """Suction on / off. The valve on this gripper is inverted: output DO1 = 0 means suction ON and
        DO1 = 1 means suction OFF (seen on the robot 28 Nov: with the old logic it sucked while going
        down and let go at the stone). PavingServer command 3 sets DO1 = 1, command 4 sets DO1 = 0."""
        self._command(4 if on else 3, timeout=5.0)

    def speed_ratio(self) -> float:
        """FlexPendant run speed (override) in percent; 100 if it cannot be read."""
        try:
            return float(self.rws.first_state(self.rws.get("/rw/panel/speedratio"))["speedratio"])
        except (RobotError, KeyError, ValueError, requests.RequestException):
            return 100.0

    def _expected_s(self, dist_mm: float, speed: float) -> float:
        """Generous time for a move: twice the nominal time at the current run speed, plus 15 s."""
        eff = max(1.0, speed * max(self.speed_ratio(), 1.0) / 100.0)
        return 2.0 * dist_mm / eff + 15.0

    def _rapid_running(self) -> bool:
        return self.rws.first_state(self.rws.get("/rw/rapid/execution"))["ctrlexecstate"] == "running"

    def _num(self, name: str) -> int:
        return int(float(self.read(name)))

    def _command(self, cmd_type: int, timeout: float, **values: str) -> None:
        """Sends one command and waits until PavingServer reports it done.

        Raises RobotError if the robot refuses it, if the program stops while it runs (collision, joint
        limit, Stop button), or if it takes longer than timeout; on a timeout the program is stopped, so the
        arm never keeps moving behind our back. Only one command is ever in flight."""
        st = self.state()
        if not st.ready_to_move:
            raise RobotError(f"robot not ready: {st.ctrl_state}, mode {st.op_mode}, RAPID running={st.rapid_running}")
        last, done = self._num("cmd_id"), self._num("done_id")
        if done != last:
            raise RobotError(f"command {last} is still running or was never finished (done_id {done}); "
                             "wait, or stop the program, reset the PP to PavingMain and start again")
        cmd_id = last + 1
        with self.rws.edit_rights():
            for name, value in {**values, "cmd_type": str(cmd_type)}.items():
                self.rws.post(f"{self.sym}/{name}/data", {"value": value})
            self.rws.post(f"{self.sym}/cmd_id/data", {"value": str(cmd_id)})  # last: this starts the command
        deadline = time.monotonic() + timeout
        polls = 0
        try:
            while self._num("done_id") < cmd_id:
                polls += 1
                if polls % 5 == 0 and not self._rapid_running():
                    # the program stopped mid-command; done_id may still have been set just before the stop
                    if self._num("done_id") >= cmd_id:
                        break
                    raise RobotError(f"program stopped during command {cmd_id} (collision, joint limit or Stop): "
                                     "check the FlexPendant event log, then PP to PavingMain and start")
                if time.monotonic() > deadline:
                    try:
                        self.stop_program()
                    finally:
                        raise RobotError(f"command {cmd_id} not finished after {timeout:.0f} s: program stopped")
                time.sleep(0.05)
        except RobotError:
            raise
        except BaseException:
            # Ctrl-C or a lost connection while the arm moves: stop the program, never leave it moving unwatched
            try:
                self.stop_program()
            finally:
                raise
        status = self._num("status")
        if status < 0:
            raise RobotError(self.read("status_msg").strip('"'))

    def set_limits(self, x: tuple, y: tuple, z: tuple) -> None:
        """Workspace box (mm, base frame) that PavingServer checks every target against."""
        values = {"lim_xmin": x[0], "lim_xmax": x[1], "lim_ymin": y[0], "lim_ymax": y[1],
                  "lim_zmin": z[0], "lim_zmax": z[1]}
        with self.rws.edit_rights():
            for name, v in values.items():
                self.rws.post(f"{self.sym}/{name}/data", {"value": f"{v:g}"})

    # ---- program handling (the robot is shared with other teams)
    def stop_program(self) -> None:
        self.rws.post("/rw/rapid/execution/stop", {"stopmode": "stop", "usetsp": "normal"})

    def start_program(self) -> None:
        self.rws.post("/rw/rapid/execution/start", {
            "regain": "continue", "execmode": "continue", "cycle": "forever",
            "condition": "none", "stopatbp": "disabled", "alltaskbytsp": "false"})

    def module_loaded(self, module: str = "PavingServer", task: str = "T_ROB1") -> bool:
        mods = self.rws.get(f"/rw/rapid/tasks/{task}/modules").get("state", [])
        return any(m.get("name") == module for m in mods)

    def install_module(self, local_file: str, task: str = "T_ROB1") -> None:
        """Copies the .mod file to the controller's HOME and loads it into the task (replacing an older copy)."""
        name = local_file.replace("\\", "/").rsplit("/", 1)[-1]
        with open(local_file, "rb") as f:
            r = self.rws.s.put(f"{self.rws.base}/fileservice/$HOME/{name}", data=f.read(),
                               headers={"Content-Type": "text/plain;v=2.0"}, timeout=self.rws.timeout)
        self.rws._check(r, f"upload {name}")
        with self.rws.edit_rights():
            self.rws.post(f"/rw/rapid/tasks/{task}/loadmod", {"modulepath": f"$HOME/{name}", "replace": "true"})

    def uninstall_module(self, module: str = "PavingServer", task: str = "T_ROB1") -> None:
        with self.rws.edit_rights():
            self.rws.post(f"/rw/rapid/tasks/{task}/unloadmod", {"module": module})

    def pp_to_routine(self, routine: str = "PavingMain", module: str = "PavingServer", task: str = "T_ROB1") -> None:
        with self.rws.edit_rights():
            self.rws.post(f"/rw/rapid/tasks/{task}/pcp/routine", {"routine": routine, "module": module, "userlevel": "false"})

    def pp_to_main(self) -> None:
        with self.rws.edit_rights():
            self.rws.post("/rw/rapid/execution/resetpp")

    def close(self) -> None:
        self.rws.logout()


def to_robtarget(p: Pose) -> str:
    q = ",".join(f"{v:.6f}" for v in p.q)
    c = ",".join(str(int(v)) for v in p.conf)
    return f"[[{p.x:.2f},{p.y:.2f},{p.z:.2f}],[{q}],[{c}],[9E+09,9E+09,9E+09,9E+09,9E+09,9E+09]]"
