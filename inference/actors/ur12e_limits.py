"""UR12e joint-target tracking with the Reality Check speed caps and protective-stop guard.

The guard predicts where each step moves the arm and trims it before it would protective-stop the real UR12e:
every joint origin (shoulder through flange) inside the safety box, J1 and J3 inside their ranges, and the flange
under 0.6 m/s. It works on the commanded target, so it keeps a margin for the servo lagging and overshooting it.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..interfaces import TargetTracker

DT = 0.05
SPEED_LIMIT = 1.5
# Joint origins and fixed roll transforms from rc_engine/assets/ur12e/ur12e.xml.
JOINT_OFFSETS = np.array([
    [0, 0, 0.1807], [0, 0, 0], [-0.6127, 0, 0], [-0.57155, 0, 0.17415],
    [0, -0.11985, -2.45816e-11], [0, 0.11655, -2.39048e-11],
])
ROLL_90 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
JOINT_ROLLS = (np.eye(3), ROLL_90, np.eye(3), np.eye(3), ROLL_90, ROLL_90.T)
# Default bracket spacer, 2f140.xml base_mount, and rc_engine/embodiment.py gripperframe.
TCP_OFFSET = 0.0244 + 0.007 + 0.100
# base_link_inertia is base_link turned 180° about z: the chain above runs in that frame.
TO_BASE_LINK = np.diag([-1.0, -1.0, 1.0])

# Protective-stop limits of the real UR12e, in the base_link frame (+x toward the table, +y left, z up).
SAFETY_BOX_MIN = np.array([-0.50, -0.60, -0.20])
SAFETY_BOX_MAX = np.array([0.95, 0.45, math.inf])  # no top plane
J1_LIMITS = (math.radians(-258.0), math.radians(-78.0))
J3_LIMITS = (math.radians(-160.0), math.radians(-30.0))
FLANGE_SPEED_LIMIT = 0.6
# Margins the guard keeps inside those limits.
BOX_MARGIN = 0.03
JOINT_MARGIN = math.radians(3.0)
FLANGE_SPEED_CAP = 0.4
FLANGE_ACCEL_CAP = 3.0  # m/s², bounds how fast the commanded flange speed may rise


def _chain(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Joint origins and axes (base_link_inertia frame) and the flange rotation."""
    origins = np.empty((6, 3))
    axes = np.empty((6, 3))
    pos, rot = np.zeros(3), np.eye(3)
    for i, (angle, offset, roll) in enumerate(zip(q, JOINT_OFFSETS, JOINT_ROLLS)):
        pos = pos + rot @ offset
        rot = rot @ roll
        origins[i] = pos
        axes[i] = rot[:, 2]
        cos, sin = math.cos(angle), math.sin(angle)
        rot = rot @ np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
    return origins, axes, rot


def joint_origins(q: np.ndarray) -> np.ndarray:
    """Base-frame origins of shoulder, upper arm, forearm, wrist 1, wrist 2 and wrist 3 (= flange = tool0)."""
    return _chain(np.asarray(q, dtype=float))[0] @ TO_BASE_LINK


def flange_position(q: np.ndarray) -> np.ndarray:
    return joint_origins(q)[5]


def endpoint_speeds(target: np.ndarray, delta: np.ndarray) -> tuple[float, float]:
    """Position-Jacobian TCP and elbow speeds evaluated at the proposed end of a control step."""
    origins, axes, rot = _chain(np.asarray(target, dtype=float))
    tcp = origins[5] + TCP_OFFSET * rot[:, 2]
    elbow = origins[2]
    tcp_speed = np.linalg.norm(delta @ np.cross(axes, tcp - origins)) / DT
    elbow_speed = np.linalg.norm(delta[:2] @ np.cross(axes[:2], elbow - origins[:2])) / DT
    return float(tcp_speed), float(elbow_speed)


def box_excess(q: np.ndarray, margin: float = BOX_MARGIN) -> float:
    """How far (m) the furthest joint origin is outside the safety box shrunk by `margin`; <= 0 inside."""
    points = joint_origins(q)
    below = (SAFETY_BOX_MIN + margin) - points
    above = points - (SAFETY_BOX_MAX - margin)
    return float(max(below.max(), above.max()))


def protective_stop_reason(q: np.ndarray, flange_velocity: np.ndarray | None = None) -> str | None:
    """The limit the real arm would protective-stop on at joint position `q`, if any (no margins)."""
    points = joint_origins(q)
    names = ("back", "right", "bottom"), ("front", "left", "top")
    for axis in range(3):
        if points[:, axis].min() < SAFETY_BOX_MIN[axis]:
            return f"plane:{names[0][axis]}"
        if points[:, axis].max() > SAFETY_BOX_MAX[axis]:
            return f"plane:{names[1][axis]}"
    if not J1_LIMITS[0] <= q[0] <= J1_LIMITS[1]:
        return "joint:J1"
    if not J3_LIMITS[0] <= q[2] <= J3_LIMITS[1]:
        return "joint:J3"
    if flange_velocity is not None and np.linalg.norm(flange_velocity) > FLANGE_SPEED_LIMIT:
        return "speed:tcp"
    return None


def _largest_fraction(ok, iterations: int = 12) -> float:
    if ok(1.0):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


class UR12eTargetTracker(TargetTracker):
    """Mirrors the engine's per-step clamp and speed scaling, then applies the protective-stop guard."""

    def __init__(self, *args: Any, safety_guard: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.safety_guard = safety_guard
        self.flange_velocity = np.zeros(3)

    def reset(self) -> None:
        super().reset()
        self.reset_motion()

    def reset_motion(self) -> None:
        """Treat the arm as at rest at the current target."""
        self.flange_velocity = np.zeros(3)

    def apply_delta(self, raw_delta: list[float], gripper: float) -> tuple[dict[str, Any], int]:
        start = np.asarray(self.target, dtype=float)
        action, clamped = super().apply_delta(raw_delta, gripper)
        delta = np.asarray(action["values"], dtype=float)
        changed = False
        if self.safety_guard:
            guarded = self.guard(start, delta)
            if not np.array_equal(guarded, delta):
                clamped += int(np.count_nonzero(guarded != delta))
                delta, changed = guarded, True
        speed_ratio = max(endpoint_speeds(start + delta, delta)) / SPEED_LIMIT
        if speed_ratio > 1.0:
            clamped += int(np.count_nonzero(delta))
            changed = True
            while speed_ratio > 1.0:
                # The engine evaluates at the *sent* endpoint, so check again after shrinking.
                delta *= 0.999 / speed_ratio
                speed_ratio = max(endpoint_speeds(start + delta, delta)) / SPEED_LIMIT
        if changed:
            action["values"] = delta.tolist()
            self.target = (start + delta).tolist()
        if self.safety_guard:
            self.flange_velocity = (flange_position(start + delta) - flange_position(start)) / DT
        return action, clamped

    def guard(self, start: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """Trim `delta` so the step from `start` keeps the arm clear of every protective-stop limit.

        A target already past a margin may still move, as long as it does not move further out."""
        delta = delta.copy()
        for joint, (lo, hi) in ((0, J1_LIMITS), (2, J3_LIMITS)):
            lo, hi = lo + JOINT_MARGIN, hi - JOINT_MARGIN
            end = start[joint] + delta[joint]
            bounded = min(max(end, min(lo, start[joint])), max(hi, start[joint]))
            if bounded != end:
                delta[joint] = bounded - start[joint]

        allowed = max(box_excess(start), 0.0) + 1e-9
        delta *= _largest_fraction(lambda s: box_excess(start + s * delta) <= allowed)

        flange = flange_position(start)
        cap = min(FLANGE_SPEED_CAP, float(np.linalg.norm(self.flange_velocity)) + FLANGE_ACCEL_CAP * DT)

        def slow_enough(s: float) -> bool:
            return float(np.linalg.norm(flange_position(start + s * delta) - flange)) / DT <= cap

        if not slow_enough(1.0):
            delta *= _largest_fraction(slow_enough)
        return delta
