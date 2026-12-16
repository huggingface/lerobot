"""Offline V1 compatibility and C01 five-ring handoff using generated reference data only."""

import csv
import json
from pathlib import Path
from shutil import copyfile
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

from scripts.DualArmLab import calibration_check as check, geometry, so101, vision_calibration as vision
from scripts.DualArmLab.calibration import board, core, handoff, synthetic, workflow

SAMPLE = Path(__file__).resolve().parents[2] / "examples/DualArmLab/calibration"
HD = (1920, 1080)


@pytest.fixture(autouse=True)
def no_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **kw: pytest.fail("Unexpected camera access"))


@pytest.fixture
def hd(tmp_path: Path) -> Path:
    for name in ("top_intrinsics", "top_to_base"):
        data = geometry.read_yaml(SAMPLE / f"{name}.yaml")
        data["image_wh"] = list(HD)
        if name == "top_intrinsics":
            data["K"] = [[1200.0, 0, 952], [0, 1190.0, 535], [0, 0, 1]]
        core.write_yaml(tmp_path / f"{name}.yaml", data)
    return tmp_path


def _project(camera: vision.TopCalibration, point: np.ndarray) -> list[float]:
    matrix = np.linalg.inv(camera.t_base_camera)
    projected = cv2.projectPoints(
        point[None],
        cv2.Rodrigues(matrix[:3, :3])[0],
        matrix[:3, 3],
        camera.intrinsics.matrix,
        camera.intrinsics.distortion,
    )[0]
    return projected.reshape(2).tolist()


@pytest.mark.parametrize("height", [20.0, 42.0])
def test_native_projection_and_cli(hd: Path, height: float, capsys: pytest.CaptureFixture[str]) -> None:
    camera = vision.TopCalibration.load(hd)
    truth = np.array([0.26, -0.06, height / 1000])
    pixel = _project(camera, truth)
    assert pixel[0] > 640
    with pytest.raises(ValueError, match="宽高"):
        camera.pixel_to_base(pixel, height_mm=height, image_wh=(640, 480))
    with pytest.raises(ValueError, match="image-wh"):
        check.camera_report(hd, pixel, height, None)
    with pytest.raises(ValueError, match="宽高"):
        check.camera_report(hd, pixel, height, None, image_wh=(1080, 1920))
    so101.main(
        [
            "calibration-check",
            "--calibration-dir",
            str(hd),
            "--image-wh",
            "1920",
            "1080",
            "--pixel",
            *map(str, pixel),
            "--height-mm",
            str(height),
            "--json",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["image_wh"] == list(HD) and report["source"] == "synthetic"
    np.testing.assert_allclose(report["point_base_m"], truth, atol=1e-9)
    assert vision.IMAGE_WH == (640, 480)


@pytest.mark.parametrize("wh", [None, [True, 1080], [1920, -1], [1920.0, 1080], [1080, 1920], [1920]])
def test_missing_mismatched_or_invalid_pair(hd: Path, wh: Any) -> None:
    path = hd / "top_to_base.yaml"
    data = geometry.read_yaml(path)
    if wh is None:
        del data["image_wh"]
    else:
        data["image_wh"] = wh
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="image_wh"):
        vision.TopCalibration.load(hd)


def test_independent_wrist_size(hd: Path) -> None:
    for name in ("wrist_intrinsics.yaml", "wrist_to_tool.yaml"):
        copyfile(SAMPLE / name, hd / name)
    top = vision.TopCalibration.load(hd)
    wrist, _ = vision.load_wrist(hd, top)
    assert wrist.image_wh == (640, 480) and top.intrinsics.image_wh == HD
    assert check.camera_report(hd, None, None, None)["wrist"] == wrist.camera_id


def test_validation_batch_respects_raw_pixel_size(hd: Path) -> None:
    camera = vision.TopCalibration.load(hd)
    path = hd / "validation.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "calibration_id",
                "height_group",
                "point_id",
                "repeat",
                "plane_height_above_table_mm",
                "reference_method",
                "reference_x_mm",
                "reference_y_mm",
                "reference_z_mm",
                "u_px",
                "v_px",
                "image_width",
                "image_height",
            ]
        )
        for group, height in zip(vision.TARGETS, (20, 42), strict=True):
            point = np.array([260, -60, height])
            writer.writerow(
                [
                    camera.intrinsics.calibration_id,
                    group,
                    "center",
                    1,
                    height,
                    "synthetic",
                    *point,
                    *_project(camera, point / 1000),
                    *HD,
                ]
            )
    with pytest.raises(ValueError, match="image-wh"):
        check.camera_report(hd, None, None, path)
    report = check.camera_report(hd, None, None, None, image_wh=HD)["validation"]
    assert report["count"] == 2 and not report["missing_groups"]
    assert all(row["errors"][check.REFERENCE]["xy_mm"] < 1e-6 for row in report["rows"])
    path.write_text(path.read_text().replace("1920,1080", "640,480", 1))
    with pytest.raises(ValueError, match="宽高"):
        check.camera_report(hd, None, None, path, image_wh=HD)


@pytest.fixture
def session(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "round"
    core.init_session(root, 20, 42)
    setup = core.read_yaml(root / "setup.yaml")
    setup.update(synthetic=True, image_size=[1024, 768], fourcc="SYNTHETIC")
    core.write_yaml(root / "setup.yaml", setup, archive=True)
    k, d = synthetic.cameras()
    frame = synthetic.write_frame(
        root,
        "extrinsics",
        "board",
        synthetic.render(k, d, np.diag([1.0, -1, -1]), np.array([0.0, 0, 460])),
        setup,
    )
    meta = core.read_yaml(frame.with_suffix(".yaml"))
    intr = {
        **meta,
        "status": "calibrated_unvalidated",
        "camera_matrix": k.tolist(),
        "distortion_coefficients": d.tolist(),
        "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
    }
    core.write_yaml(root / "top_intrinsics.yaml", intr, archive=True)
    return root, frame


def test_board_stage_never_generates_robot_extrinsics(session: tuple[Path, Path]) -> None:
    root, frame = session
    out = root / "handoff"
    results = handoff.replay(root, frame)
    with pytest.raises(ValueError, match="640×480"):
        handoff.export(out, *results)
    assert not out.exists()
    handoff.export(out, *results, native_size=True)
    assert not (out / "top_to_base.yaml").exists()
    pose = geometry.read_yaml(out / "T_camera_board.yaml")
    assert pose["source"] == "synthetic" and pose["board_points_mm"]["Q03"] == [0, 0, 0]
    assert pose["T_camera_board"][2][3] == pytest.approx(0.46, abs=0.004)
    with (out / "board_pairs_template.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5 and all(not row["base_z_mm"] for row in rows)
    with pytest.raises(ValueError, match="禁止覆盖"):
        handoff.export(out, *results, native_size=True)
    with pytest.raises(ValueError, match="尚未求出"):
        handoff.replay(root, frame, with_base=True)
    frame.write_bytes(frame.read_bytes() + b"x")
    with pytest.raises(ValueError, match="Image changed"):
        handoff.replay(root, frame)


def test_real_and_synthetic_cannot_mix(session: tuple[Path, Path]) -> None:
    root, frame = session
    setup = core.read_yaml(root / "setup.yaml")
    setup["synthetic"] = False
    core.write_yaml(root / "setup.yaml", setup, archive=True)
    with pytest.raises(ValueError, match="real/synthetic"):
        handoff.replay(root, frame)


def test_c01_to_team_base_crosscheck(session: tuple[Path, Path]) -> None:
    root, frame = session
    setup = core.read_yaml(root / "setup.yaml")
    setup.update(base_xyz_source="synthetic truth", same_fixed_setup_confirmed=True, table_z_base_mm=-15.0)
    core.write_yaml(root / "setup.yaml", setup, archive=True)
    with (root / "base_points.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["point_id", "base_x_mm", "base_y_mm", "base_z_mm"])
        for name, xyz in zip(board.GEOMETRY["point_ids"], board.board_points() + [200, -50, 40], strict=True):
            writer.writerow([name, *xyz])
    workflow.extrinsics(root, frame)
    with pytest.raises(ValueError, match="平行"):
        handoff.replay(root, frame, with_base=True)
    setup["table_parallel_base_xy_confirmed"] = True
    core.write_yaml(root / "setup.yaml", setup, archive=True)
    out = root / "handoff"
    handoff.export(out, *handoff.replay(root, frame, with_base=True), native_size=True)
    model = vision.TopCalibration.load(out)
    assert model.intrinsics.source == "synthetic" and model.table_d_m == pytest.approx(-0.015)
    for height in (20, 42):
        point = model.pixel_to_base([512, 384], height_mm=height, image_wh=(1024, 768))
        np.testing.assert_allclose(point * 1000, [200, -50, height - 15], atol=1)
    path = root / "base_points.csv"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Base reference points changed"):
        handoff.replay(root, frame, with_base=True)


def test_validation_translation_is_read_only_and_never_promotes_synthetic(tmp_path: Path) -> None:
    root = tmp_path / "synthetic"
    synthetic.run_self_test(root)
    setup = core.read_yaml(root / "setup.yaml")
    setup["table_parallel_base_xy_confirmed"] = True
    core.write_yaml(root / "setup.yaml", setup, archive=True)
    source_hashes = {p: core.digest(p) for p in root.rglob("*") if p.is_file()}
    result = handoff.replay(root, root / "images/extrinsics/board.png", with_base=True)
    out = tmp_path / "output"
    handoff.export(out, *result, validation_root=root, native_size=True)
    with (out / "validation.csv").open() as actual, (SAMPLE / "validation_template.csv").open() as template:
        expected = next(csv.reader(template))
        reader = csv.DictReader(actual)
        assert reader.fieldnames and reader.fieldnames[: len(expected)] == expected
        assert all(row["probe_x_mm"] == row["tool_offset_id"] == row["t_state_ns"] == "" for row in reader)
    summary = core.read_yaml(out / "validation_summary.yaml")
    assert summary["team_projection_checked"] and not summary["physical_accuracy_verified"]
    assert source_hashes == {p: core.digest(p) for p in root.rglob("*") if p.is_file()}
    report = check.camera_report(out, None, None, None, image_wh=(1024, 768))
    assert report["validation"]["count"] == 10 and report["validation"]["missing_groups"] == []
    path = root / "validation_input.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["u_px"] = str(float(rows[0]["u_px"]) + 40)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=core.VALIDATION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="超过 5 mm"):
        handoff.export(tmp_path / "invalid", *result, validation_root=root, native_size=True)
    assert not (tmp_path / "invalid").exists()
