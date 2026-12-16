"""Hardware-free checks for the live C01 diagnostic viewer."""

import cv2 as cv
import numpy as np
import pytest

from scripts.DualArmLab.calibration import live_xyz as live


def tracker():
    intr = {
        "image_size": [640, 480],
        "camera_matrix": [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
        "distortion_coefficients": [0.0] * 5,
    }
    pose = {"T_board_from_camera": [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 420], [0, 0, 0, 1]]}
    matrix = np.eye(4)
    matrix[:3, 3] = [0.1, -0.05, 0.01]
    return live.Tracker(intr, pose, matrix, (20, 42), "test")


def scene(angle: float, count: int):
    image = np.full((480, 640, 3), 235, np.uint8)
    rim = cv.boxPoints(((320, 240), (146, 114), angle))
    cv.fillConvexPoly(image, np.int32(rim), (155, 155, 155))
    cv.rectangle(image, (309, 229), (331, 251), (23, 23, 23), -1)
    for x in (138, 455)[:count]:
        cv.rectangle(image, (x, 229), (x + 24, 253), (23, 23, 23), -1)
    return image


@pytest.mark.parametrize("angle", [0.0, -16.0, 36.0, 74.0])
def test_auto_find_rotation_and_clear_on_loss(angle):
    model = tracker()
    result, _, _ = model.analyze(scene(angle, 1))
    assert result["allowed_for_motion"] is False
    assert result["physical_accuracy_verified"] is False
    np.testing.assert_allclose(result["rim"]["estimated_base_mm"], [100, -50, 52], atol=1.0)
    np.testing.assert_allclose(result["cube"]["estimated_base_mm"], [-36, -50.8, 30], atol=1.0)
    assert result["distances"]["table_mm"] == pytest.approx(136, abs=1.2)
    for count in [0, 2]:
        result, _, _ = model.analyze(scene(angle, count))
        assert result["rim"] and result["cube"] is None and result["distances"] is None
    result, _, _ = model.analyze(np.zeros((480, 640, 3), np.uint8))
    assert result["cube"] is result["rim"] is result["distances"] is None


def test_table_and_base_plane_must_not_be_conflated():
    cube = {"board_mm": [0, 0, 20], "estimated_base_mm": [0, 0, 0]}
    rim = {"board_mm": [30, 40, 42], "estimated_base_mm": [30, 22, 40]}
    d = live.distances(cube, rim)
    assert d["table_mm"] == pytest.approx(50)
    assert d["base_xy_mm"] == pytest.approx(np.hypot(30, 22))
    assert d["space_mm"] == pytest.approx(np.hypot(50, 22))
    assert d["base_delta_mm"] == [30, 22, 40]
