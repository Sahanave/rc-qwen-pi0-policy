"""UR12e joint-target tracking with the Reality Check TCP and elbow speed caps."""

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


def endpoint_speeds(target: np.ndarray, delta: np.ndarray) -> tuple[float, float]:
    """Position-Jacobian speeds evaluated at the proposed end of a control step."""
    origins = np.empty((6, 3))
    axes = np.empty((6, 3))
    pos, rot = np.zeros(3), np.eye(3)
    for i, (q, offset, roll) in enumerate(zip(target, JOINT_OFFSETS, JOINT_ROLLS)):
        pos = pos + rot @ offset
        rot = rot @ roll
        origins[i] = pos
        axes[i] = rot[:, 2]
        cos, sin = math.cos(q), math.sin(q)
        rot = rot @ np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
    tcp = pos + TCP_OFFSET * rot[:, 2]
    elbow = origins[2]
    tcp_speed = np.linalg.norm(delta @ np.cross(axes, tcp - origins)) / DT
    elbow_speed = np.linalg.norm(delta[:2] @ np.cross(axes[:2], elbow - origins[:2])) / DT
    return float(tcp_speed), float(elbow_speed)


class UR12eTargetTracker(TargetTracker):
    def apply_delta(self, raw_delta: list[float], gripper: float) -> tuple[dict[str, Any], int]:
        start = np.asarray(self.target)
        action, clamped = super().apply_delta(raw_delta, gripper)
        delta = np.asarray(action["values"])
        speed_ratio = max(endpoint_speeds(start + delta, delta)) / SPEED_LIMIT
        if speed_ratio > 1.0:
            clamped += int(np.count_nonzero(delta))
            while speed_ratio > 1.0:
                # The engine evaluates at the *sent* endpoint, so check again after shrinking.
                delta *= 0.999 / speed_ratio
                speed_ratio = max(endpoint_speeds(start + delta, delta)) / SPEED_LIMIT
            action["values"] = delta.tolist()
            self.target = (start + delta).tolist()
        return action, clamped
