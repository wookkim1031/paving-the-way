"""Stand-in for the GoFa: same interface, no hardware. Moves take time proportional to distance / speed."""
import math
import time

from .base import Pose, RobotError, RobotState

LIMITS = {"x": (-1500, -300), "y": (-800, 800), "z": (50, 900)}  # same defaults as PavingServer.mod


class FakeRobot:
    def __init__(self, start: Pose = Pose(-1294.7, -143.3, 667.7), time_scale: float = 0.1, verbose: bool = True,
                 *, limits=None):
        self._pose = start
        self._vacuum = False
        self.time_scale = time_scale  # 0.1 = ten times faster than real
        self.verbose = verbose
        self.limits = limits
        self.log: list[tuple] = []

    def state(self) -> RobotState:
        return RobotState(ctrl_state="motoron", op_mode="AUTO", rapid_running=True, extra={"fake": True})

    def pose(self) -> Pose:
        return self._pose

    def joints(self) -> list:
        """A fixed, plausible pose over the paving bed: the fake robot has no kinematics."""
        return [-154.8, 74.7, -23.2, 0.7, 35.9, -241.7]

    def move(self, target: Pose, speed: float = 50.0, linear: bool = True, timeout: float = 60.0) -> None:
        limits = LIMITS if self.limits is None else self.limits
        for axis, (lo, hi) in limits.items():
            if not lo <= getattr(target, axis) <= hi:
                raise RobotError("target outside workspace limits")
        speed = max(1.0, min(speed, 100.0))
        dist = math.dist((self._pose.x, self._pose.y, self._pose.z), (target.x, target.y, target.z))
        time.sleep(dist / speed * self.time_scale)
        self._say(f"{'MoveL' if linear else 'MoveJ'} to ({target.x:.1f}, {target.y:.1f}, {target.z:.1f}) "
                  f"at {speed:g} mm/s, {dist:.0f} mm")
        self.log.append(("move", target, speed, linear))
        self._pose = target

    def vacuum(self, on: bool) -> None:
        self._vacuum = on
        self._say(f"vacuum {'on' if on else 'off'}")
        self.log.append(("vacuum", on))

    def close(self) -> None:
        pass

    def _say(self, text: str) -> None:
        if self.verbose:
            print(f"[fake robot] {text}")
