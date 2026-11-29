import math

import numpy as np
import pytest

from inference.actors import ur12e_limits as limits
from inference.actors.ur12e_limits import (
    SAFETY_BOX_MAX, SAFETY_BOX_MIN, UR12eTargetTracker, box_excess, flange_position, joint_origins,
    protective_stop_reason,
)
from inference.config import ActorConfig
from inference.interfaces import ACTOR_REGISTRY, HOME_Q

HOME = np.array(HOME_Q)


def test_joint_origins_match_engine_base_frame():
    # rc_engine ur12e.xml at HOME, read from MuJoCo in the base_link frame.
    expected = [[0, 0, 0.1807], [0, 0, 0.1807], [-0.1724, -0.0367, 0.7675],
                [0.4102, -0.0908, 0.6464], [0.5274, -0.0659, 0.6454], [0.5264, -0.0661, 0.5288]]
    np.testing.assert_allclose(joint_origins(HOME), expected, atol=2e-4)
    assert protective_stop_reason(HOME) is None


def drive(tracker, raw, steps):
    reasons = []
    for _ in range(steps):
        start = np.array(tracker.target)
        action, _ = tracker.apply_delta(list(raw), 0.5)
        end = np.array(tracker.target)
        np.testing.assert_allclose(end - start, action["values"], atol=1e-12)
        assert max(map(abs, action["values"])) <= 0.05 + 1e-12
        speed = np.linalg.norm(flange_position(end) - flange_position(start)) / limits.DT
        reasons.append(protective_stop_reason(end, np.array([speed, 0, 0])))
    return np.array(tracker.target), reasons


@pytest.mark.parametrize("raw, limit", [
    ([0, 0.05, 0.05, 0, 0, 0], "plane:bottom"),   # reach down into the table
    ([0.05, 0, 0, 0, 0, 0], "plane:left"),        # pan to the left
    ([-0.05, 0, 0, 0, 0, 0], "plane:right"),
    ([0, -0.05, 0, 0, 0, 0], "plane:back"),        # lift and fold over the back
    ([0, 0, 0.05, 0, 0, 0], "joint:J3"),           # straighten the elbow
    ([0, 0.05, 0.05, 0.05, 0, 0], "plane:front"),
])
def test_guard_keeps_targets_inside_limits(raw, limit):
    unguarded, reasons = drive(UR12eTargetTracker(safety_guard=False), raw, 120)
    assert any(r is not None for r in reasons)
    guarded, reasons = drive(UR12eTargetTracker(), raw, 300)
    assert reasons == [None] * 300
    assert box_excess(guarded, 0.0) < 0
    lo, hi = limits.J1_LIMITS
    assert lo < guarded[0] < hi
    lo, hi = limits.J3_LIMITS
    assert lo < guarded[2] < hi


def test_guard_caps_flange_speed_at_long_reach():
    tracker = UR12eTargetTracker()
    tracker.target = [-2.932, -0.9, -1.0, -1.365, 1.570, 0.615]
    tracker.reset_motion()
    speeds = []
    for _ in range(40):
        start = np.array(tracker.target)
        tracker.apply_delta([0.03, -0.03, 0.03, 0, 0, 0], 0.5)
        speeds.append(np.linalg.norm(flange_position(tracker.target) - flange_position(start)) / limits.DT)
    assert max(speeds) <= limits.FLANGE_SPEED_CAP + 1e-6 < limits.FLANGE_SPEED_LIMIT
    assert speeds[0] < speeds[-1]  # ramps up instead of jumping to the cap


def test_guard_lets_an_outside_target_move_back_in():
    tracker = UR12eTargetTracker()
    tracker.target = [*HOME[:2], math.radians(-29.0), *HOME[3:]]
    tracker.reset_motion()
    for _ in range(20):
        tracker.apply_delta([0, 0, -0.05, 0, 0, 0], 0.5)
    assert tracker.target[2] < math.radians(-30.0)


def test_guard_can_be_disabled():
    raw = [0, 0, 0.05, 0, 0, 0]
    tracker = UR12eTargetTracker(safety_guard=False)
    action, clamped = tracker.apply_delta(raw, 0.5)
    assert action["values"] == raw and clamped == 0


@pytest.mark.parametrize("kind", ["lerobot_pi0", "lerobot_pi05"])
def test_guard_is_on_by_default_for_pi0_and_pi05(kind):
    actor = ACTOR_REGISTRY[kind](ActorConfig(type=kind, model_path="/nonexistent", device="cpu"))
    assert isinstance(actor.tracker, UR12eTargetTracker) and actor.tracker.safety_guard
    # An absolute target past the elbow limit is trimmed at the guard's margin.
    for _ in range(80):
        actor.tracker.abs_target_to_delta([*HOME[:2], 0.0, *HOME[3:]], 0.5)
    assert actor.tracker.target[2] <= limits.J3_LIMITS[1] - limits.JOINT_MARGIN + 1e-9


def test_box_planes_are_the_published_values():
    np.testing.assert_allclose(SAFETY_BOX_MIN, [-0.50, -0.60, -0.20])
    np.testing.assert_allclose(SAFETY_BOX_MAX[:2], [0.95, 0.45])
    assert math.isinf(SAFETY_BOX_MAX[2])


def test_unclipped_full_step_stays_exactly_at_the_step_limit():
    tracker = UR12eTargetTracker()
    tracker.target = [-2.9320280000000003, *HOME[1:]]
    action, _ = tracker.apply_delta([0.05, 0, 0, 0, 0, 0], 0.5)
    assert abs(action["values"][0]) <= 0.05
