import numpy as np
import pytest

from scripts.eval_perception_stage_a import box_scores, projected_box, yaw_rotation


def test_projects_from_mujoco_camera_axes_and_clips_to_frame():
    position = np.array([2, 3, 4])
    rotation = yaw_rotation(np.pi / 2)
    camera = position, rotation, 90
    camera_points = np.array([[-1, -2, -2], [4, 1, -2]])
    points = camera_points @ rotation.T + position
    np.testing.assert_allclose(projected_box(points, camera, (101, 201)), [74.75, 24.75, 200, 100])
    assert projected_box(np.array([[2, 3, 5]]), camera, (101, 201)) is None


def test_box_scores_distinguish_misses_and_zero_overlap():
    truth = np.array([0, 0, 10, 10])
    assert box_scores(truth, None) == (0.0, None)
    assert box_scores(truth, truth) == (1.0, 0.0)
    assert box_scores(truth, np.array([5, 0, 15, 10])) == pytest.approx((1 / 3, 5.0))
    assert box_scores(truth, np.array([11, 0, 21, 10])) == (0.0, 11.0)
