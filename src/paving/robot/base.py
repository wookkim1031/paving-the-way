"""What every robot (real GoFa, fake) offers to the rest of the program."""
from dataclasses import dataclass, field
from math import isfinite
from typing import Protocol


@dataclass
class Pose:
    """Tool point in the robot base frame: position in mm, orientation as quaternion (w, x, y, z)."""
    x: float
    y: float
    z: float
    q: tuple = (0.0, 0.0, 1.0, 0.0)
    conf: tuple = (0, 0, 0, 0)  # ABB arm configuration cf1, cf4, cf6, cfx

    def moved(self, dx=0.0, dy=0.0, dz=0.0) -> "Pose":
        return Pose(self.x + dx, self.y + dy, self.z + dz, self.q, self.conf)


@dataclass
class RobotState:
    ctrl_state: str            # "motoron", "motoroff", "guardstop", "emergencystop", ...
    op_mode: str               # "AUTO", "MANR", "MANF"
    rapid_running: bool
    extra: dict = field(default_factory=dict)

    @property
    def ready_to_move(self) -> bool:
        return self.ctrl_state == "motoron" and self.rapid_running


class RobotError(RuntimeError):
    """A command was refused or failed on the robot."""


def normalize_move_speed(speed: float) -> float:
    """Validate the requested TCP speed in mm/s and apply the controller's minimum."""
    if not isfinite(speed):
        raise ValueError("move speed must be finite")
    return max(1.0, speed)


class Robot(Protocol):
    def state(self) -> RobotState: ...
    def pose(self) -> Pose: ...
    def joints(self) -> list: ...
    def move(self, target: Pose, speed: float = 50.0, linear: bool = True, timeout: float = 60.0) -> None: ...
    def vacuum(self, on: bool) -> None: ...
