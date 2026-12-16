"""Known geometry only. No camera, robot or user measurements."""

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.DualArmLab import vision_calibration
from scripts.DualArmLab.calibration import board, capture, core, field, handeye as he, synthetic, visual


def rigid(angles, translation):
    result = np.eye(4)
    result[:3, :3] = cv2.Rodrigues(np.asarray(angles, float))[0]
    result[:3, 3] = translation
    return result


def truth():
    x = rigid([0.08, -0.03, 0.19], [0.035, -0.025, 0.055])
    base = rigid([0, 0, 0.32], [0.2, -0.15, 0.01])
    wrist = []
    tool = []
    for i in range(25):
        b = rigid(
            [0.30 * np.sin(0.9 * i), 0.28 * np.cos(0.8 * i), 0.20 * np.sin(0.37 * i)],
            [0.019 * np.cos(i), 0.012 * np.sin(i), 0.31 + 0.02 * np.sin(0.7 * i)],
        )
        b[:3, :3] = b[:3, :3] @ np.diag([1, -1, -1])
        wrist.append(b)
        tool.append(base @ np.linalg.inv(b) @ np.linalg.inv(x))
    return x, tool, wrist


def fk(t, clock):
    return {
        "version": 1,
        "source": "follower",
        "base_frame": "base_link",
        "tool_frame": "gripper_frame_link",
        "length_unit": "m",
        "arm_id": "test",
        "model_sha256": "model",
        "servo_calibration_sha256": "cal",
        "outside_model": [],
        "t_state_ns": clock,
        "T_base_tool": t.tolist(),
    }


def test_known_transform_and_holdout_separation():
    x, g, c = truth()
    first, report = he.estimate(g, c)
    np.testing.assert_allclose(first, x, atol=1e-9)
    assert report["fit"]["count"] == 20 and report["held_out"]["count"] == 5
    assert report["held_out"]["translation_max_mm"] < 1e-6
    c[-1][0, 3] += 0.012
    second, report = he.estimate(g, c)
    np.testing.assert_allclose(first, second, atol=1e-12)
    assert report["held_out"]["translation_max_mm"] == pytest.approx(12)


def test_degenerate_and_repeated():
    _, g, c = truth()
    with pytest.raises(ValueError, match="20"):
        he.estimate(g[:20], c[:20])
    with pytest.raises(ValueError, match="重复"):
        he.estimate(g[:24] + g[:1], c)
    with pytest.raises(ValueError, match="转动"):
        he.estimate([rigid([0, 0, 0.04 * i], [0, 0, 0.2]) for i in range(25)], c)


@pytest.mark.parametrize(
    "bad",
    [
        {"length_unit": "mm"},
        {"tool_frame": "tcp"},
        {"source": "state"},
        {"outside_model": ["J2"]},
        {"arm_id": "different"},
        {"t_state_ns": 1},
    ],
)
def test_bad_fk_or_time(bad):
    a = fk(np.eye(4), 1)
    b = {**fk(np.eye(4), 3), **bad}
    with pytest.raises(ValueError):
        he.stationary(a, b, 2)


def test_motion():
    with pytest.raises(ValueError, match="停稳"):
        he.stationary(fk(np.eye(4), 1), fk(rigid([0, 0, 0], [0.01, 0, 0]), 3), 2)


def test_wrist_handeye_raw_replay_and_main_load(tmp_path, monkeypatch):
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: pytest.fail("hardware"))
    x, g, c = truth()
    k = np.array([[630.0, 0.0, 320.0], [0.0, 620.0, 240.0], [0.0, 0.0, 1.0]])
    d = np.zeros(5)
    intr = {
        "camera_role": "wrist",
        "image_size": [640, 480],
        "fourcc": "SYNTHETIC",
        "camera_identity": {"synthetic": "test"},
        "synthetic": True,
        "camera_matrix": k.tolist(),
        "distortion_coefficients": d.tolist(),
        "board_sha256": core.digest(board.BOARD_PATH),
    }
    for i, (a, b) in enumerate(zip(g, c, strict=True), 1):
        folder = tmp_path / f"P{i:02d}"
        folder.mkdir()
        raw = synthetic.render(k, d, b[:3, :3], b[:3, 3] * 1000)[:480, :640].copy()
        capture.save_png(folder / "raw.png", raw)
        t, rms = he.observe(cv2.imread(str(folder / "raw.png")), intr)
        before = fk(a, 3 * i)
        after = fk(a, 3 * i + 2)
        before["source"] = after["source"] = "synthetic"
        core.write_yaml(
            folder / "pair.yaml",
            {
                "id": i,
                "split": "fit" if i <= 20 else "held_out",
                "length_unit": "m",
                "K_sha256": "mock",
                "image_sha256": core.digest(folder / "raw.png"),
                "before": before,
                "after": after,
                "t_image_available_ns": 3 * i + 1,
                "T_wrist_board": t.tolist(),
                "rms_px": rms,
            },
        )
    out = he.deliver(tmp_path, intr, "mock", "SYNTHETIC-01")
    report = core.read_yaml(out / "handeye_errors.yaml")
    assert report["source"] == "synthetic" and not report["physical_accuracy_verified"]
    sample = Path(__file__).resolve().parents[2] / "examples/DualArmLab/calibration"
    for name in ("top_intrinsics.yaml", "top_to_base.yaml"):
        shutil.copyfile(sample / name, out / name)
    model = vision_calibration.TopCalibration.load(out)
    wrist, actual = vision_calibration.load_wrist(out, model)
    assert wrist.image_wh == (640, 480)
    dist, angle = he.difference(actual, x)
    assert dist < 5 and angle < 1
    assert report["held_out"]["translation_max_mm"] < 5
    (tmp_path / "P01/raw.png").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="原图"):
        he.read_pairs(tmp_path, intr, "mock")


def test_wrist_center_and_stability():
    k = np.array([[570.0, 0.0, 320.0], [0.0, 575.0, 240.0], [0.0, 0.0, 1.0]])
    d = np.array([-0.2, 0.05, 0.0, 0.0, 0.0])
    intr = {"image_size": [640, 480], "camera_matrix": k.tolist(), "distortion_coefficients": d.tolist()}
    obj = np.array(
        [[-20.0, -20.0, 0.0], [20.0, -20.0, 0.0], [20.0, 20.0, 0.0], [-20.0, 20.0, 0.0], [0.0, 0.0, 0.0]]
    )
    uv = cv2.projectPoints(obj, np.array([0.5, 0.1, 0.15]), np.array([3.0, 4.0, 250.0]), k, d)[0].reshape(
        -1, 2
    )
    np.testing.assert_allclose(visual.corner_center(uv[:4], intr), uv[4], atol=0.01)
    with pytest.raises(ValueError):
        visual.corner_center(uv[[0, 2, 1, 3]], intr)
    with pytest.raises(ValueError):
        visual.choose([("t", None, {"points": uv})] * 7)


def test_field_rejects_wrong_frame(monkeypatch):
    class Fake:
        def isOpened(self):  # noqa: N802 - OpenCV API
            return True

        def set(self, *args):
            pass

        def read(self):
            return True, np.zeros((1080, 1920, 3), np.uint8)

        def release(self):
            self.released = True

    fake = Fake()
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: fake)
    with pytest.raises(ValueError, match="640×480"):
        field.read_stream("fake", count=1)
    assert fake.released


def test_handeye_joint_status() -> None:
    limits = dict.fromkeys(
        ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"), (-90, 90)
    )
    row = {"state": [0, -95, 0, 93, 90, 100], "outside_model": ["J2", "J4"]}
    preview = he.joint_status(row, limits)
    assert "J5 +90.00°" in preview and "J6" not in preview and preview.count("超限") == 2
    detail = he.joint_status(row, limits, outside_only=True)
    assert "J2 -95.00°" in detail and "J4 +93.00°" in detail and "J1" not in detail
    assert "[-90.00°, 90.00°]" in detail
