"""C01 relative-distance diagnostics with synthetic measurements only."""

import cv2 as cv
import numpy as np
import pytest

from scripts.DualArmLab.calibration import positions as pos


def test_height_is_not_part_of_horizontal_distance():
    data = np.array([[100, 150, 10, -20, 20], [200, 300, 40, 20, 42]], float)
    assert pos.distances(data) == pytest.approx((50, np.hypot(50, 22)))
    data[:, 2:4] += [60, -45]
    assert pos.distances(data)[0] == pytest.approx(50)


def test_spread_detects_motion_of_either_target_without_pixel_units():
    samples = np.zeros((12, 2, 5))
    samples[-1, 0, :2] = [100, 200]
    assert pos.spread(samples) == 0
    samples[-1, 1, 2:4] = [3, 4]
    assert pos.spread(samples) == 5


@pytest.mark.parametrize("target", pos.TARGETS)
def test_exclude_inside_tray_and_find_outside_cube(target):
    gray = np.full((480, 640), 220, np.uint8)
    rim = np.float32([[245, 175], [390, 175], [390, 300], [245, 300]])
    gray[204:229, 308:333] = 20
    assert not pos.blocks(gray, rim)
    _, x, y = target
    gray[y - 12 : y + 13, x - 12 : x + 13] = 20
    found = pos.blocks(gray, rim)
    assert len(found) == 1
    np.testing.assert_allclose(found[0].mean(axis=0), [x, y], atol=1)
    gray[302:327, 70:95] = 20
    assert len(pos.blocks(gray, rim)) == 2


def test_missing_rim_must_not_reuse_guide():
    guide = np.float32([[245, 175], [390, 175], [390, 300], [245, 300]])
    blank = np.zeros((480, 640), np.uint8)
    assert pos.find_rim(blank, guide, cv.createLineSegmentDetector()) is None


def test_height_projection_with_downward_camera():
    intr = {
        "image_size": [640, 480],
        "camera_matrix": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
        "distortion_coefficients": [0.0] * 5,
    }
    pose = {"T_board_from_camera": [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 420], [0, 0, 0, 1]]}
    quad = np.float32([[360, 230], [380, 230], [380, 250], [360, 250]])
    np.testing.assert_allclose(pos.measure(quad, intr, pose, 20), [370, 240, 40, 0, 20], atol=1e-6)
    np.testing.assert_allclose(pos.measure(quad, intr, pose, 42), [370, 240, 37.8, 0, 42], atol=1e-6)
