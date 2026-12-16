# 用途  验证 SO-101 离线正运动学、工具偏移、相机投影和视觉交接文件。
# 环境  在仓库根目录激活 dualarmlab，FK 用例另需 kinematics，其他用例不依赖 Placo。
# 入口  pytest 运行，模拟设备读写用例另见 test_DualArmLab_so101.py。
# 帮助  python -m pytest --help
# 示例  python -m pytest -q tests/scripts/test_DualArmLab_calibration.py
# 说明  仅使用仓库合成样例和临时文件，不连接设备，不写入个人标定。
"""Offline checks for the SO-101 geometry boundary."""

import csv
import json
from dataclasses import replace
from pathlib import Path
from shutil import copytree
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

from scripts.DualArmLab import calibration_check as check, geometry, pose, so101, vision_calibration as vision

SAMPLE = Path(__file__).resolve().parents[2] / "examples/DualArmLab/calibration"
EXAMPLE = ["calibration-check", "--calibration-dir", str(SAMPLE)]


@pytest.fixture
def fk() -> pose.FollowerFK:
    pytest.importorskip("placo")
    return pose.FollowerFK()


@pytest.fixture
def camera() -> vision.TopCalibration:
    return vision.TopCalibration.load(SAMPLE)


def test_fk_matches_reference_and_ignores_opening(fk: pose.FollowerFK) -> None:
    zero = fk.compute([0] * 6)
    np.testing.assert_allclose(
        np.array(zero["T_base_tool"])[:3, 3], [0.3913614702, -0.0000092121, 0.2264697102], atol=1e-9
    )
    state = [10, -15, 20, 45, 30]
    row = fk.compute([*state, 100])
    expected = [
        [-0.7503110819, -0.1905405796, 0.6330304636, 0.2943846258],
        [-0.3320235054, 0.9366449549, -0.1116092305, -0.0491040755],
        [-0.5716587026, -0.2939226360, -0.7660390407, 0.0995772884],
        [0, 0, 0, 1],
    ]
    np.testing.assert_allclose(row["T_base_tool"], expected, atol=1e-9)
    assert row["T_base_tool"] == fk.compute([*state, 0])["T_base_tool"]
    assert row["T_base_tcp"] is None and row["T_base_probe"] is None
    assert row["base_frame"] == "base_link" and row["tool_frame"] == "gripper_frame_link"
    assert row["t_state_ns"] is None
    outside = fk.compute([0, 0, 0, 96.18, 0, 30])
    assert outside["state"][3] == 96.18 and outside["outside_model"] == ["J4"]


@pytest.mark.parametrize(
    "state", [[0] * 5, [0] * 5 + [101], [0] * 5 + [True], [0] * 5 + [np.nan], [2048] * 6]
)
def test_bad_states(fk: pose.FollowerFK, state: list) -> None:
    with pytest.raises(ValueError):
        fk.compute(state)


def test_log_never_substitutes_requested_action(fk: pose.FollowerFK, tmp_path: Path) -> None:
    path = tmp_path / "motion.jsonl"
    old = {"event": "frame", "seq": 1, "elapsed_ms": 10, "follower": {f"J{i}": 10 * i for i in range(1, 7)}}
    live = {**old, "seq": 2, "state": [1, 2, 3, 4, 5, 6], "t_state_ns": 513, "action": [8] * 6}
    bad = {"event": "frame", "seq": 3, "command": [9] * 6, "leader": [0] * 6}
    path.write_text("\n".join(map(json.dumps, [{"event": "start"}, old, live, bad])))
    (first,) = pose.log_poses(fk, path, 1)
    assert first["state"] == [10, 20, 30, 40, 50, 60] and first["t_state_ns"] is None
    (second,) = pose.log_poses(fk, path, 2)
    assert second["state"] == live["state"] and second["t_state_ns"] == 513
    with pytest.raises(ValueError, match="实测"):
        list(pose.log_poses(fk, path, None))
    with pytest.raises(ValueError, match="未找到"):
        list(pose.log_poses(fk, path, 4))


def test_fit_pivot_and_use_in_tool_axes(fk: pose.FollowerFK, tmp_path: Path) -> None:
    file = tmp_path / "offset.yaml"
    args = [
        "calibrate-tcp",
        "--samples",
        str(SAMPLE / "pivot.jsonl"),
        "--kind",
        "probe",
        "--output",
        str(file),
    ]
    so101.main(args)
    cal = geometry.read_yaml(file)
    assert cal["source"] == "synthetic" and cal["fit"]["max_mm"] < 1e-5
    np.testing.assert_allclose(np.array(cal["T_tool_probe"])[:3, 3], [0.003, -0.002, 0.012], atol=1e-9)
    for sample in cal["samples"]:
        row = pose.apply_offset(fk.compute(sample["state"]), cal)
        assert row["T_base_tcp"] is None and row["tool_offset_id"] == cal["tool_offset_id"]
        np.testing.assert_allclose(np.array(row["T_base_probe"])[:3, 3], cal["pivot_base_m"], atol=1e-9)
    with pytest.raises(ValueError, match="J6"):
        pose.apply_offset(fk.compute([0] * 6), cal)
    with pytest.raises(ValueError, match="实机"):
        pose.apply_offset(fk.compute([0] * 5 + [40], source="follower"), cal)
    with pytest.raises(SystemExit, match="1"):
        so101.main(args)
    assert geometry.read_yaml(file) == cal


def test_fit_refuses_mixed_inputs_and_bad_residual(fk: pose.FollowerFK, tmp_path: Path) -> None:
    samples = [
        fk.compute(json.loads(line)["state"]) for line in (SAMPLE / "pivot.jsonl").read_text().splitlines()
    ]
    changed = dict(samples[0], servo_calibration_sha256="different")
    with pytest.raises(ValueError, match="混用"):
        pose.calibrate_tool([changed, *samples[1:]], "tcp", 2)
    with pytest.raises(ValueError, match="开度"):
        pose.calibrate_tool([fk.compute([0] * 6), *samples], "tcp", 2)
    cal = pose.calibrate_tool(samples, "tcp", 2)
    assert pose.apply_offset(samples[0], cal)["T_base_tcp"] is not None
    cal["T_tool_tcp"][0][3] += 1
    with pytest.raises(ValueError, match="文件已改变"):
        pose.apply_offset(samples[0], cal)
    path = tmp_path / "samples.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [fk.compute([0] * 5 + [40]), *samples]))
    out = tmp_path / "bad.yaml"
    with pytest.raises(SystemExit, match="1"):
        so101.main(
            [
                "calibrate-tcp",
                "--kind",
                "tcp",
                "--samples",
                str(path),
                "--max-error-mm",
                "1",
                "--output",
                str(out),
            ]
        )
    assert not out.exists()


def test_pivot_rejects_one_axis_and_board_rejects_collinear_points() -> None:
    poses = [np.eye(4) for _ in range(5)]
    for i, matrix in enumerate(poses):
        matrix[:3, :3] = cv2.Rodrigues(np.array([0.0, 0, 0.2 * i]))[0]
    with pytest.raises(ValueError, match="退化"):
        geometry.fit_pivot(poses)
    with pytest.raises(ValueError, match="至少"):
        geometry.fit_pivot(poses[:2])
    xyz = np.arange(12).reshape(4, 3)
    with pytest.raises(ValueError, match="共线"):
        geometry.fit_board(xyz, xyz)


def test_board_and_pnp_recover_camera_direction(camera: vision.TopCalibration) -> None:
    path = SAMPLE / "board_pairs.csv"
    report = check.board_report(path)
    assert report["fit"]["count"] == 5 and report["fit"]["max_mm"] < 1e-5
    with path.open() as stream:
        pairs = list(csv.DictReader(stream))
    board = np.array([[float(p[f"board_{k}_mm"]) for k in "xyz"] for p in pairs]) / 1000
    pixels = np.array([[float(p["u_px"]), float(p["v_px"])] for p in pairs])
    ok, rotation, t = cv2.solvePnP(board, pixels, camera.intrinsics.matrix, camera.intrinsics.distortion)
    assert ok
    camera_board = np.eye(4)
    camera_board[:3, :3] = cv2.Rodrigues(rotation)[0]
    camera_board[:3, 3] = t[:, 0]
    recovered = geometry.base_from_camera(report["T_base_board"], camera_board)
    np.testing.assert_allclose(recovered, camera.t_base_camera, atol=1e-7)


def test_observation_handoff_keeps_original_image_and_time(camera: vision.TopCalibration) -> None:
    def detect(target: str = "cube_top", index: int = 10) -> dict:
        return camera.project_observation(
            target,
            (299.91627215, 280.21953308),
            height_mm=30,
            image_wh=(640, 480),
            frame_index=index,
            t_image_available_ns=123456789,
        )

    data = json.loads(json.dumps(detect()))
    assert data["source"] == "synthetic" and data["calibration_id"] == "SYNTHETIC-01"
    assert data["image_wh"] == [640, 480] and data["frame_index"] == 10
    assert data["t_image_available_ns"] == 123456789 and data["base_frame"] == "base_link"
    assert data["workspace_checked"] and "action" not in data
    np.testing.assert_allclose(data["point_base_m"], [0.26, -0.06, 0.03], atol=1e-9)
    with pytest.raises(ValueError, match="目标平面"):
        detect("cube_side")
    with pytest.raises(ValueError, match="frame_index"):
        detect(index=-1)


def test_tilted_plane_and_wrong_height(camera: vision.TopCalibration) -> None:
    uv = [299.91627215, 280.21953308]
    point = camera.pixel_to_base(uv, height_mm=30, image_wh=(640, 480))
    np.testing.assert_allclose(point, [0.26, -0.06, 0.03], atol=1e-9)
    table = camera.pixel_to_base(uv, height_mm=0, image_wh=(640, 480))
    assert np.linalg.norm((point - table)[:2]) * 1000 == pytest.approx(5.26354, abs=1e-4)
    normal = np.array([0.0, 0.6, 0.8])
    tilted = replace(camera, normal=normal, table_d_m=float(normal @ point - 0.015))
    np.testing.assert_allclose(tilted.pixel_to_base(uv, height_mm=15, image_wh=(640, 480)), point, atol=1e-9)


@pytest.mark.parametrize(
    ("uv", "height", "wh", "message"),
    [
        ([320, 240], 0, (1280, 720), "宽高"),
        ([-1, 200], 20, (640, 480), "原图"),
        ([640, 100], 10, (640, 480), "原图"),
        ([320, 240], float("nan"), (640, 480), "有限"),
        ([320, 240], 600, (640, 480), "前方"),
        ([0, 0], 20, (640, 480), "工作区"),
    ],
)
def test_invalid_projection(
    camera: vision.TopCalibration, uv: list, height: float, wh: tuple[int, int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        camera.pixel_to_base(uv, height_mm=height, image_wh=wh)


def test_parallel_ray_and_wrist_frame(camera: vision.TopCalibration) -> None:
    parallel = replace(camera, normal=camera.t_base_camera[:3, 0])
    with pytest.raises(ValueError, match="平行"):
        parallel.pixel_to_base([320, 240], height_mm=0, image_wh=(640, 480))
    intrinsic, wrist = vision.load_wrist(SAMPLE, camera)
    assert intrinsic.camera_id != camera.intrinsics.camera_id
    tool = np.eye(4)
    tool[:3, :3] = cv2.Rodrigues(np.array([0, 0, np.pi / 2]))[0]
    tool[:3, 3] = [0.2, 0.1, 0.3]
    np.testing.assert_allclose(geometry.base_from_wrist(tool, wrist)[:3, 3], [0.194, 0.112, 0.25])


@pytest.mark.parametrize(
    ("file", "key", "value"),
    [
        ("top_intrinsics", "model", "fisheye"),
        ("top_intrinsics", "pixel_space", "rectified"),
        ("top_intrinsics", "image_wh", [480, 640]),
        ("top_intrinsics", "D", [0] * 6),
        ("top_intrinsics", "K", np.zeros((3, 3)).tolist()),
        ("top_to_base", "length_unit", "mm"),
        ("top_to_base", "calibration_id", "other"),
        ("top_to_base", "camera", "wrist"),
        ("top_to_base", "T_base_camera", np.diag([1, 1, -1, 1]).tolist()),
        ("top_to_base", "T_camera_board", np.eye(4).tolist()),
        ("top_to_base", "table_normal_base", [0, 0, -1]),
        ("top_to_base", "workspace_xy_m", [[0.2, 0.15], [0, 1]]),
        ("wrist_to_tool", "tool_frame", "gripper_link"),
        ("wrist_to_tool", "camera_id", "other"),
    ],
)
def test_invalid_handoff(tmp_path: Path, file: str, key: str, value: Any) -> None:
    root = copytree(SAMPLE, tmp_path / "test")
    path = root / f"{file}.yaml"
    data = geometry.read_yaml(path)
    data[key] = value
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        check.camera_report(root, None, None, None)


def test_example_statistics_and_threshold(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit, match="1"):
        so101.main([*EXAMPLE, "--json", "--max-error-mm", "0.4"])
    result = json.loads(capsys.readouterr().out)
    assert not result["within_limit"] and result["source"] == "synthetic"
    assert result["validation"]["count"] == 10 and not result["validation"]["missing_groups"]
    for group in result["validation"]["groups"].values():
        assert group["points"] == 5 and group["min_repeats"] == 1
        assert group["comparisons"][check.REFERENCE]["max_xy_mm"] < 1e-6
        assert group["comparisons"][check.PAIR]["p95_xy_mm"] == pytest.approx(0.5, abs=1e-6)
        assert group["comparisons"][check.PROBE]["max_abs_dz_mm"] == pytest.approx(0.2)


def test_top_without_wrist_or_validation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for name in ("top_intrinsics.yaml", "top_to_base.yaml"):
        (tmp_path / name).write_bytes((SAMPLE / name).read_bytes())
    result = check.camera_report(tmp_path, None, None, None)
    assert result["wrist"] is None and result["validation"] is None
    with pytest.raises(SystemExit, match="1"):
        so101.main(["calibration-check", "--calibration-dir", str(tmp_path), "--max-error-mm", "1"])
    assert "未提供验证数据" in capsys.readouterr().err
    (tmp_path / "wrist_intrinsics.yaml").write_bytes((SAMPLE / "wrist_intrinsics.yaml").read_bytes())
    with pytest.raises(FileNotFoundError, match="wrist_to_tool"):
        check.camera_report(tmp_path, None, None, None)


def test_wrong_camera_axis_without_board_evidence(tmp_path: Path) -> None:
    root = copytree(SAMPLE, tmp_path / "wrong-axis")
    path = root / "top_to_base.yaml"
    extr = geometry.read_yaml(path)
    del extr["T_base_board"], extr["T_camera_board"]
    matrix = np.eye(4)
    matrix[2, 3] = 0.5
    extr["T_base_camera"] = matrix.tolist()
    path.write_text(yaml.safe_dump(extr))
    with pytest.raises(ValueError, match="光轴"):
        vision.TopCalibration.load(root)


def test_reject_blank_templates_and_show_file_and_line(camera: vision.TopCalibration) -> None:
    with pytest.raises(ValueError, match=r"validation_template.csv 第 2 行.*calibration_id"):
        check.validate_points(camera, SAMPLE / "validation_template.csv")
    with pytest.raises(ValueError, match=r"board_pairs_template.csv 第 2 行.*calibration_id"):
        check.board_report(SAMPLE / "board_pairs_template.csv")


def test_relative_only_partial_and_duplicate_rows(camera: vision.TopCalibration, tmp_path: Path) -> None:
    with (SAMPLE / "validation.csv").open() as stream:
        row = next(csv.DictReader(stream))
    path = tmp_path / "validation.csv"

    def write_rows(*values: dict) -> None:
        with path.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(values)

    row["reference_x_mm"] = ""
    write_rows(row)
    with pytest.raises(ValueError, match="reference_x_mm"):
        check.validate_points(camera, path)
    row["reference_y_mm"] = row["reference_z_mm"] = ""
    write_rows(row, row)
    with pytest.raises(ValueError, match="重复"):
        check.validate_points(camera, path)
    write_rows(row, dict(row, repeat="2", t_state_ns="1.2"))
    with pytest.raises(ValueError, match="第 3 行.*t_state_ns"):
        check.validate_points(camera, path)
    write_rows(row, dict(row, repeat="2", u_px="300", t_state_ns="1100500"))
    report = check.validate_points(camera, path)
    assert report["rows"][1]["t_state_ns"] == 1100500
    assert report["missing_groups"] == ["box_opening"]
    summary = report["groups"]["cube_top"]
    assert check.REFERENCE not in summary["comparisons"]
    assert summary["min_repeats"] == 2 and summary["max_radius_xy_mm_by_point"]["center"] > 0


@pytest.mark.parametrize(
    "args",
    [
        ["pose", "--seq", "1"],
        ["pose", "--state", "0", "0", "0", "0", "0", "50", "--watch"],
        ["calibrate-tcp", "--kind", "tcp"],
        [*EXAMPLE, "--pixel", "300", "240"],
        [*EXAMPLE, "--height-mm", "10"],
        [*EXAMPLE, "--board-pairs", "file.csv"],
    ],
)
def test_invalid_options(args: list[str]) -> None:
    with pytest.raises(SystemExit):
        so101.main(args)
