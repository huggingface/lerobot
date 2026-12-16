"""Synthetic checks; never opens a camera or sends a robot command."""

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.DualArmLab.calibration import board, core, workflow
from scripts.DualArmLab.calibration.capture import save_png
from scripts.DualArmLab.calibration.synthetic import cameras, poses, render


@pytest.fixture(autouse=True)
def no_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: pytest.fail("Hardware access in synthetic test"))


def test_center_origin_and_mm() -> None:
    np.testing.assert_array_equal(board.board_points()[2], [0, 0, 0])
    assert board.GEOMETRY["units"] == "mm"
    assert np.isclose(np.linalg.norm(board.board_points()[1] - board.board_points()[0]), 44)


@pytest.mark.parametrize("angle", [0.0, np.pi / 2, np.pi, -np.pi / 2])
def test_five_ring_marker_rotation(angle: float) -> None:
    k, _ = cameras()
    d = np.zeros(5)
    rotation = cv2.Rodrigues(np.array([0.15, -0.2, angle]))[0] @ np.diag([1.0, -1, -1])
    translation = np.array([0.0, 0, 430])
    detection = board.detect_board(render(k, d, rotation, translation))
    assert detection["found"], detection.get("reason")
    truth = cv2.projectPoints(board.board_points(), cv2.Rodrigues(rotation)[0], translation, k, d)[0].reshape(
        -1, 2
    )
    assert np.max(np.linalg.norm(detection["points"] - truth, axis=1)) < 1


@pytest.mark.parametrize("mode", ["missing", "wrong", "mirror"])
def test_direction_marker_rejection(mode: str) -> None:
    k, d = cameras()
    rotation, translation = poses()[0]
    image = render(
        k, d, rotation, translation, marker_id=8 if mode == "wrong" else 7, marker=mode != "missing"
    )
    if mode == "mirror":
        image = cv2.flip(image, 1)
    assert not board.detect_board(image)["found"]


def test_distorted_edge_order_uses_corrected_geometry_and_returns_raw_pixels() -> None:
    k = np.array([[570.0, 0, 512], [0, 575.0, 384], [0, 0, 1]])
    d = np.array([-0.32, 0.08, 0, 0, 0])
    rotation = np.diag([1.0, -1.0, -1.0])
    translation = np.array([-250.0, 85.0, 345.0])
    found = board.detect_board(render(k, d, rotation, translation), k, d)
    assert found["found"], found.get("reason")
    truth = cv2.projectPoints(board.board_points(), cv2.Rodrigues(rotation)[0], translation, k, d)[0]
    assert np.max(np.linalg.norm(found["points"] - truth.reshape(5, 2), axis=1)) < 1
    assert not board.detect_board(render(k, d, rotation, translation, marker_id=8), k, d)["found"]


def test_all_synthetic_intrinsic_views() -> None:
    k, d = cameras()
    for rotation, translation in poses():
        result = board.detect_board(render(k, d, rotation, translation))
        assert result["found"], result.get("reason")


@pytest.mark.parametrize("distance", [44.0, 42.0])
def test_intrinsics_known_points(distance: float) -> None:
    k, d = cameras()
    points = [
        cv2.projectPoints(board.board_points() * (distance / 44.0), cv2.Rodrigues(r)[0], t, k, d)[0].reshape(
            -1, 2
        )
        for r, t in poses()
    ]
    result = workflow.fit_intrinsic_points(points, (1024, 768), distance)
    np.testing.assert_allclose(result["camera_matrix"], k, atol=0.2)


def model_fixture() -> tuple[dict, dict, dict, np.ndarray]:
    k, d = cameras()
    transform = np.eye(4)
    transform[:3, :3] = np.diag([1.0, -1, -1])
    transform[:3, 3] = [200, -50, 500]
    intr = {
        "status": "calibrated_unvalidated",
        "camera_matrix": k.tolist(),
        "distortion_coefficients": d.tolist(),
        "image_size": [1024, 768],
    }
    ext = {
        "status": "calibrated_unvalidated",
        "units": "mm",
        "T_base_from_camera": transform.tolist(),
        "reference_points_base_mm": (board.board_points() + [200, -50, 40]).tolist(),
    }
    setup = {"table_z_base_mm": 0.0, "block_top_height_mm": 12.0, "box_rim_height_mm": 48.0}
    return setup, intr, ext, transform


def project_base(point: list[float], intr: dict, transform: np.ndarray) -> np.ndarray:
    inv = np.linalg.inv(transform)
    camera = inv[:3, :3] @ point + inv[:3, 3]
    return cv2.projectPoints(
        camera[None],
        np.zeros(3),
        np.zeros(3),
        np.array(intr["camera_matrix"]),
        np.array(intr["distortion_coefficients"]),
    )[0].reshape(2)


@pytest.mark.parametrize("surface", ["block_top", "box_rim"])
def test_pixel_to_base_two_heights(surface: str) -> None:
    setup, intr, ext, transform = model_fixture()
    truth = [245.0, -10.0, core.surface_z(setup, surface)]
    uv = project_base(truth, intr, transform)
    actual = core.pixel_to_base(uv, intr, ext, truth[2])
    np.testing.assert_allclose(actual, truth, atol=1e-5)
    wrong = core.pixel_to_base(uv, intr, ext, 0.0)
    assert np.linalg.norm(wrong[:2] - truth[:2]) > 0.5


@pytest.mark.parametrize("distance", [44.0, 42.0])
def test_extrinsic_transform_direction(distance: float) -> None:
    _, intr, _, transform = model_fixture()
    intr["printed_center_distance_mm"] = distance
    physical_points = board.board_points() * (distance / 44.0)
    base_from_board = np.eye(4)
    base_from_board[:3, 3] = [200, -50, 40]
    camera_from_board = np.linalg.inv(transform) @ base_from_board
    k = np.array(intr["camera_matrix"])
    d = np.array(intr["distortion_coefficients"])
    points = cv2.projectPoints(
        physical_points, cv2.Rodrigues(camera_from_board[:3, :3])[0], camera_from_board[:3, 3], k, d
    )[0].reshape(-1, 2)
    pairs = {
        name: p.tolist()
        for name, p in zip(board.GEOMETRY["point_ids"], physical_points + [200, -50, 40], strict=True)
    }
    result = core.base_extrinsics(points, intr, pairs)
    np.testing.assert_allclose(result["T_base_from_camera"], transform, atol=1e-5)
    assert result["printed_center_distance_mm"] == distance
    for z in (20.0, 42.0):
        truth = [245.0, -10.0, z]
        uv = project_base(truth, intr, transform)
        np.testing.assert_allclose(core.pixel_to_base(uv, intr, result, z), truth, atol=1e-5)


def test_pixel_to_base_strong_distortion_at_edge() -> None:
    _, intr, ext, transform = model_fixture()
    intr["camera_matrix"] = [[570.0, 0, 512], [0, 575.0, 384], [0, 0, 1]]
    intr["distortion_coefficients"] = [-0.32, 0.08, 0, 0, 0]
    truth = [656.0, -242.0, 20.0]
    uv = project_base(truth, intr, transform)
    np.testing.assert_allclose(core.pixel_to_base(uv, intr, ext, 20.0), truth, rtol=0, atol=1e-5)


def test_bad_units_and_unknown_height_rejected() -> None:
    points = board.board_points()
    with pytest.raises(ValueError, match="units"):
        core.rigid_fit(points, (points + [200, -50, 40]) / 1000)
    setup, _, _, _ = model_fixture()
    setup["table_z_base_mm"] = None
    with pytest.raises(ValueError, match="finite"):
        core.surface_z(setup, "block_top")


def validation_fixture() -> tuple[list[dict], dict, dict, dict]:
    setup, intr, ext, transform = model_fixture()
    rows = []
    positions = {
        "center": [200, -50],
        "left_front": [140, -110],
        "right_front": [260, -110],
        "left_back": [140, 10],
        "right_back": [260, 10],
    }
    for surface in core.SURFACES:
        z = core.surface_z(setup, surface)
        for name, xy in positions.items():
            truth = [*xy, z]
            uv = project_base(truth, intr, transform)
            rows.append(
                {
                    "point_id": surface + "_" + name,
                    "surface": surface,
                    "region": name,
                    "image": "synthetic.png",
                    "u_px": uv[0],
                    "v_px": uv[1],
                    "true_x_mm": xy[0],
                    "true_y_mm": xy[1],
                    "true_z_mm": z,
                    "reference_uncertainty_mm": 0.2,
                    "measurement_source": "Synthetic independent known reference",
                }
            )
    return rows, setup, intr, ext


def test_held_out_validation_both_surfaces() -> None:
    rows, setup, intr, ext = validation_fixture()
    result, summary = core.validate_rows(rows, setup, intr, ext)
    assert len(result) == 10 and summary["passed"]
    assert summary["max_error_xy_mm"] < 1e-5
    with pytest.raises(ValueError, match="four surrounding"):
        core.validate_rows(rows[:-1], setup, intr, ext)


def test_validation_fails_true_position_error() -> None:
    rows, setup, intr, ext = validation_fixture()
    rows[0]["true_x_mm"] += 8
    _, summary = core.validate_rows(rows, setup, intr, ext)
    assert not summary["passed"]


def test_validation_rejects_fitted_reference() -> None:
    rows, setup, intr, ext = validation_fixture()
    ext["reference_points_base_mm"].append([rows[0]["true_x_mm"], rows[0]["true_y_mm"], rows[0]["true_z_mm"]])
    with pytest.raises(ValueError, match="overlaps"):
        core.validate_rows(rows, setup, intr, ext)


def write_frame(root: Path, purpose: str, name: str, image: np.ndarray, setup: dict) -> Path:
    path = core.image_directory(root, purpose) / (name + ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_png(path, image)
    core.write_yaml(
        path.with_suffix(".yaml"),
        {
            "setup_id": setup["setup_id"],
            "synthetic": True,
            "board_sha256": core.digest(board.BOARD_PATH),
            "printed_center_distance_mm": board.printed_center_distance(setup),
            "image_sha256": core.digest(path),
            "image_size": [1024, 768],
            "camera_identity": {"synthetic": "known camera"},
            "fourcc": "SYNTHETIC",
            "purpose": purpose,
        },
    )
    return path


@pytest.mark.parametrize("distance", [44.0, 42.0])
def test_end_to_end_intrinsics_extrinsics_validation(tmp_path: Path, distance: float) -> None:
    root = tmp_path / "C01"
    core.init_session(root, 12, 48, distance)
    scale = distance / 44.0
    setup = core.read_yaml(root / "setup.yaml")
    setup.update(
        synthetic=True,
        image_size=[1024, 768],
        fourcc="SYNTHETIC",
        table_z_base_mm=0.0,
        image_layout="numbered_round" if distance == 42.0 else "legacy",
        base_xyz_source="Synthetic known world frame",
        same_fixed_setup_confirmed=True,
    )
    core.write_yaml(root / "setup.yaml", setup, archive=True)
    k, d = cameras()
    for i, (rotation, translation) in enumerate(poses()):
        # Rendering nominal geometry at t/scale is equivalent to uniformly scaled
        # rings AND marker at t. Keep the known camera/world transform unchanged.
        write_frame(root, "intrinsics", str(i), render(k, d, rotation, translation / scale), setup)
    workflow.intrinsics(root)
    _, truth_intr, _, transform = model_fixture()
    bb = np.eye(4)
    bb[:3, 3] = [200, -50, 40]
    cb = np.linalg.inv(transform) @ bb
    image = write_frame(root, "extrinsics", "board", render(k, d, cb[:3, :3], cb[:3, 3] / scale), setup)
    with (root / "base_points.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["point_id", "base_x_mm", "base_y_mm", "base_z_mm"])
        for name, p in zip(
            board.GEOMETRY["point_ids"], board.board_points() * scale + [200, -50, 40], strict=True
        ):
            writer.writerow([name, *p])
    workflow.extrinsics(root, image)
    rows, _, _, _ = validation_fixture()
    validation_image = write_frame(root, "validation", "heldout", np.full((768, 1024), 210, np.uint8), setup)
    for row in rows:
        row["image"] = str(validation_image.relative_to(root))
    with (root / "validation_input.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=core.VALIDATION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = workflow.validate(root)
    assert summary["passed"] and summary["synthetic"]
    assert summary["xy_statistics_mm"]["count"] == 10
    assert summary["xy_by_surface_mm"]["block_top"]["count"] == 5
    saved = core.read_yaml(root / "top_to_base.yaml")
    assert saved["team_interface"]["translation_units"] == "m"
    np.testing.assert_allclose(saved["team_interface"]["T_base_camera"], core.transform_in_meters(saved))
    uv = project_base([220.0, -30.0, 12.0], truth_intr, transform)
    preview = workflow.map_pixel(root, validation_image, uv.tolist(), "block_top", True)
    assert np.linalg.norm(np.array(preview["base_xyz_mm"]) - [220.0, -30.0, 12.0]) < 1
    assert not preview["robot_command"]
    with pytest.raises(ValueError, match="real validation"):
        workflow.map_pixel(root, validation_image, uv.tolist(), "block_top", False)
    # A changed print size must invalidate even preview mapping; legacy omitted
    # fields mean nominal geometry and may not silently match this smaller board.
    setup["printed_center_distance_mm"] = 43.0
    core.write_yaml(root / "setup.yaml", setup, archive=True)
    with pytest.raises(ValueError, match="Printed board size changed"):
        workflow.map_pixel(root, validation_image, uv.tolist(), "block_top", True)
    setup["printed_center_distance_mm"] = distance
    core.write_yaml(root / "setup.yaml", setup, archive=True)
    # Replacing intrinsics invalidates the stored extrinsic transform.
    intr = core.read_yaml(root / "top_intrinsics.yaml")
    intr["revision"] = "changed"
    core.write_yaml(root / "top_intrinsics.yaml", intr, archive=True)
    with pytest.raises(ValueError, match="Intrinsics changed"):
        workflow.models(root)


def test_provisional_fit_cannot_replace_intrinsics(tmp_path: Path) -> None:
    root = tmp_path / "provisional"
    core.init_session(root)
    setup = core.read_yaml(root / "setup.yaml")
    setup.update(synthetic=True, image_size=[1024, 768], fourcc="SYNTHETIC")
    core.write_yaml(root / "setup.yaml", setup, archive=True)
    original = core.digest(root / "top_intrinsics.yaml")
    k, d = cameras()
    for i, (r, t) in enumerate(poses()[:20]):
        write_frame(root, "intrinsics", f"Q{i + 1:02d}", render(k, d, r, t, marker=i != 19), setup)
    with pytest.raises(ValueError, match="20 accepted views"):
        workflow.intrinsics(root)
    assert core.digest(root / "top_intrinsics.yaml") == original


def test_preview_only_uses_matching_model(tmp_path: Path) -> None:
    from scripts.DualArmLab.calibration.capture import preview_intrinsics

    k, d = cameras()
    profile = {
        "camera_identity": {"serial": "fixture"},
        "image_size": [1024, 768],
        "fourcc": "MJPG",
        "setup_id": "a",
        "board_sha256": core.digest(board.BOARD_PATH),
        "synthetic": False,
    }
    assert preview_intrinsics(tmp_path, profile) == (None, None)
    core.write_yaml(
        tmp_path / "top_intrinsics.yaml",
        dict(
            **profile,
            status="calibrated_unvalidated",
            camera_matrix=k.tolist(),
            distortion_coefficients=d.tolist(),
        ),
    )
    shown_k, shown_d = preview_intrinsics(tmp_path, profile)
    np.testing.assert_array_equal(shown_k, k)
    np.testing.assert_array_equal(shown_d, d)
    assert preview_intrinsics(tmp_path, {**profile, "image_size": [640, 480]}) == (None, None)
    assert preview_intrinsics(tmp_path, {**profile, "camera_identity": {"serial": "b"}}) == (None, None)


def test_pending_templates_are_not_results(tmp_path: Path) -> None:
    root = tmp_path / "C01"
    core.init_session(root)
    assert core.read_yaml(root / "top_intrinsics.yaml")["status"] == "not_calibrated"
    assert core.read_yaml(root / "top_to_base.yaml")["T_base_from_camera"] is None
    with pytest.raises(ValueError, match="pending"):
        workflow.models(root)
    assert len((root / "validation.csv").read_text().splitlines()) == 1


def test_camera_node_renumbering_keeps_identity() -> None:
    from scripts.DualArmLab.calibration.capture import check_profile

    profile = {
        "camera_identity": {
            "selected_path": "/dev/v4l/by-id/example",
            "resolved_node": "/dev/video0",
            "serial": "A",
        },
        "image_size": [1024, 768],
        "fourcc": "MJPG",
        "setup_id": "example",
        "board_sha256": "geometry",
        "synthetic": False,
    }
    current = {**profile, "camera_identity": {**profile["camera_identity"], "resolved_node": "/dev/video4"}}
    check_profile(current, profile)
    current["camera_identity"]["serial"] = "B"
    with pytest.raises(ValueError, match="camera_identity"):
        check_profile(current, profile)


@pytest.mark.parametrize("height", [-1.0, float("nan"), float("inf")])
def test_invalid_height_does_not_create_session(tmp_path: Path, height: float) -> None:
    root = tmp_path / "bad"
    with pytest.raises(ValueError, match="finite"):
        core.init_session(root, height, 42)
    assert not root.exists()


def test_four_base_references_with_empty_template_row() -> None:
    rows = [
        {"point_id": name, "base_x_mm": str(p[0]), "base_y_mm": str(p[1]), "base_z_mm": str(p[2])}
        for name, p in zip(board.GEOMETRY["point_ids"], board.board_points(), strict=True)
    ]
    rows[-1].update(base_x_mm="", base_y_mm="", base_z_mm="")
    assert len(workflow.read_base_points(rows)) == 4
    rows[-1]["base_x_mm"] = "1"
    with pytest.raises(ValueError, match="Partially"):
        workflow.read_base_points(rows)


def test_complete_self_test_and_reference_invalidation(tmp_path: Path) -> None:
    from scripts.DualArmLab.calibration.synthetic import run_self_test

    root = tmp_path / "offline"
    summary = run_self_test(root)
    assert summary["passed"] and summary["synthetic"]
    assert summary["held_out_intrinsic_views"] >= 10
    assert not summary["physical_accuracy_verified"] and not summary["hardware_opened"]
    with pytest.raises(FileExistsError):
        run_self_test(root)
    with (root / "base_points.csv").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="Base reference points changed"):
        workflow.models(root)


def test_validation_input_change_invalidates_mapping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    setup, intr, ext, transform = model_fixture()
    setup["synthetic"] = False
    for name in ("top_intrinsics.yaml", "top_to_base.yaml", "setup.yaml", "validation_input.csv"):
        (tmp_path / name).write_text("initial")
    summary = {
        "passed": True,
        "synthetic": False,
        "validated_hulls_base_xy_mm": {"block_top": [[140, -110], [260, -110], [260, 10], [140, 10]]},
    }
    for key, file in (
        ("intrinsics_sha256", "top_intrinsics.yaml"),
        ("extrinsics_sha256", "top_to_base.yaml"),
        ("setup_sha256", "setup.yaml"),
        ("input_sha256", "validation_input.csv"),
    ):
        summary[key] = core.digest(tmp_path / file)
    core.write_yaml(tmp_path / "validation_summary.yaml", summary)
    monkeypatch.setattr(workflow, "models", lambda _root: (setup, intr, ext))
    monkeypatch.setattr(workflow, "image_record", lambda *_: (None, {}))
    monkeypatch.setattr(workflow, "check_profile", lambda *_: None)
    uv = project_base([200, -50, 12], intr, transform).tolist()
    assert workflow.map_pixel(tmp_path, tmp_path / "object.png", uv, "block_top", False)[
        "validated_for_this_surface"
    ]
    (tmp_path / "validation_input.csv").write_text("corrected measurement")
    with pytest.raises(ValueError, match="validation input changed"):
        workflow.map_pixel(tmp_path, tmp_path / "object.png", uv, "block_top", False)


def test_failed_validation_is_cli_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from scripts.DualArmLab.calibration import __main__ as cli

    monkeypatch.setattr(sys, "argv", ["calibration", "validate"])
    monkeypatch.setattr(cli, "validate", lambda _: {"passed": False})
    with pytest.raises(ValueError, match="validation failed"):
        cli.main()


def test_missing_device_explains_configuration(tmp_path: Path) -> None:
    from scripts.DualArmLab.calibration.capture import capture

    root = tmp_path / "new-camera"
    core.init_session(root)
    with pytest.raises(ValueError, match="camera_device"):
        capture(root, "intrinsics")


def test_capture_saves_raw_frame_and_releases_camera(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.DualArmLab.calibration import capture as capture_module

    root = tmp_path / "capture"
    core.init_session(root, printed_center_distance_mm=42.0)
    setup = core.read_yaml(root / "setup.yaml")
    setup["camera_device"] = "/dev/v4l/by-path/example"
    core.write_yaml(root / "setup.yaml", setup, archive=True)
    frame = np.full((480, 640, 3), 200, np.uint8)

    class FakeCamera:
        released = False

        def isOpened(self) -> bool:  # noqa: N802 - OpenCV method name
            return True

        def set(self, *_):
            return True

        def get(self, _):
            return cv2.VideoWriter_fourcc(*"YUYV")

        def read(self):
            return True, frame.copy()

        def release(self):
            self.released = True

    camera = FakeCamera()
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: camera)
    monkeypatch.setattr(capture_module, "identity", lambda _: {"serial": "fake"})
    monkeypatch.setattr(capture_module, "require_unambiguous_path", lambda *_: None)
    monkeypatch.setenv("DISPLAY", ":fake")
    monkeypatch.setattr(cv2, "getBuildInformation", lambda: "GUI: fake")
    for name in ("namedWindow", "resizeWindow", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *_: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    keys = iter([ord("s"), ord("s"), ord("q")])
    monkeypatch.setattr(cv2, "waitKey", lambda *_: next(keys))
    capture_module.capture(root, "objects")
    paths = list((root / "images/objects").glob("*.png"))
    assert sorted(path.name for path in paths) == ["Q01.png", "Q02.png"] and camera.released
    actual, meta = capture_module.image_record(root, paths[0])
    np.testing.assert_array_equal(actual, frame)
    assert meta["purpose"] == "objects" and not meta["synthetic"]
    assert meta["printed_center_distance_mm"] == 42.0
    assert meta["capture_id"] == paths[0].stem and meta["captured_at"]
    capture_module.check_profile(meta, meta)
    legacy_meta = {k: v for k, v in meta.items() if k != "printed_center_distance_mm"}
    with pytest.raises(ValueError, match="printed board size"):
        capture_module.check_profile(meta, legacy_meta)
    core.write_yaml(paths[0].with_suffix(".yaml"), legacy_meta, archive=True)
    with pytest.raises(ValueError, match="printed board size"):
        capture_module.image_record(root, paths[0])


def test_team_default_capture_profile_and_meter_boundary(tmp_path: Path) -> None:
    root = tmp_path / "new"
    core.init_session(root)
    setup = core.read_yaml(root / "setup.yaml")
    assert setup["image_size"] == [640, 480] and setup["fourcc"] == "YUYV"
    _, _, ext, original = model_fixture()
    converted = core.transform_in_meters(ext)
    np.testing.assert_allclose(converted[:3, 3], [0.2, -0.05, 0.5])
    np.testing.assert_array_equal(converted[:3, :3], original[:3, :3])
    np.testing.assert_array_equal(ext["T_base_from_camera"], original)
    with pytest.raises(ValueError, match="convert twice"):
        core.transform_in_meters({**ext, "units": "m"})


@pytest.mark.parametrize("distance", [0.0, -42.0, float("nan"), float("inf"), None, True])
def test_invalid_print_size_does_not_create_session(tmp_path: Path, distance: float) -> None:
    root = tmp_path / "bad-print"
    with pytest.raises(ValueError, match="finite and positive"):
        core.init_session(root, printed_center_distance_mm=distance)
    assert not root.exists()


def test_round_isolation_resume_and_cli_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from scripts.DualArmLab.calibration import __main__ as cli
    from scripts.DualArmLab.calibration.rounds import select_round

    template = tmp_path / "settings"
    collection = tmp_path / "图片"
    core.init_session(template, 20, 42, 42)
    setup = core.read_yaml(template / "setup.yaml")
    setup.update(
        camera_device="/dev/v4l/by-path/main",
        table_z_base_mm=123,
        base_xyz_source="old reference",
        same_fixed_setup_confirmed=True,
    )
    core.write_yaml(template / "setup.yaml", setup, archive=True)
    received = []
    monkeypatch.setattr(cli, "capture", lambda root, purpose, device: received.append((root, purpose)))
    base = ["calibration", "--root", str(template), "--rounds-dir", str(collection)]

    def run(args: list[str]) -> None:
        monkeypatch.setattr(sys, "argv", base + args)
        cli.main()

    run(["capture", "--purpose", "intrinsics"])
    first = select_round(collection)
    assert first.name == "第001次标定"
    current = core.read_yaml(first / "setup.yaml")
    assert current["camera_device"] == setup["camera_device"]
    assert current["printed_center_distance_mm"] == 42
    assert current["block_top_height_mm"] == 20 and current["box_rim_height_mm"] == 42
    assert current["setup_id"] != setup["setup_id"]
    assert current["table_z_base_mm"] is None and current["base_xyz_source"] is None
    assert not current["same_fixed_setup_confirmed"]
    assert core.image_directory(first, "intrinsics") == first
    assert core.image_directory(first, "intrinsics_validation") == first / "独立检查"
    first_image = first / "Q01.png"
    first_image.write_bytes(b"preserve first round")
    saved_hash = core.digest(first_image)
    run(["capture", "--purpose", "intrinsics", "--resume"])
    assert received[-1][0] == first
    run(["capture", "--purpose", "intrinsics"])
    second = select_round(collection)
    assert second.name == "第002次标定" and not (second / "Q01.png").exists()
    assert core.read_yaml(second / "setup.yaml")["setup_id"] != current["setup_id"]
    assert core.read_yaml(second / "top_intrinsics.yaml")["status"] == "not_calibrated"
    run(["capture", "--purpose", "intrinsics_validation"])
    assert received[-1] == (second, "intrinsics_validation")
    monkeypatch.setattr(cli, "intrinsics", lambda root: received.append((root, "fit")))
    run(["intrinsics"])
    assert received[-1] == (second, "fit")
    run(["--round", "1", "intrinsics"])
    assert received[-1] == (first, "fit")
    assert select_round(collection) == second and core.digest(first_image) == saved_hash
    with pytest.raises(ValueError, match="real picture collection"):
        run(["self-test", "--output", str(first / "synthetic")])
    assert not (first / "synthetic").exists()


def test_numbered_images_do_not_reuse_existing_or_partial_pairs(tmp_path: Path) -> None:
    from scripts.DualArmLab.calibration.capture import next_capture_path

    assert next_capture_path(tmp_path).name == "Q01.png"
    (tmp_path / "Q01.png").write_bytes(b"one")
    (tmp_path / "Q03.yaml").write_text("orphaned sidecar")
    assert next_capture_path(tmp_path).name == "Q04.png"
    (tmp_path / "Q40.png").write_bytes(b"forty")
    assert next_capture_path(tmp_path).name == "Q41.png"


def test_round_pointer_rejects_outside_folder(tmp_path: Path) -> None:
    from scripts.DualArmLab.calibration.rounds import select_round

    collection = tmp_path / "pictures"
    collection.mkdir()
    core.write_yaml(collection / "current_round.yaml", {"directory": "../第001次标定"})
    with pytest.raises(ValueError, match="Invalid current round"):
        select_round(collection)


def test_statistics_count_individual_points() -> None:
    stats = core.error_statistics([0.0, 1.0, 2.0, 3.0, 4.0])
    assert stats["count"] == 5 and stats["median"] == 2.0 and stats["max"] == 4.0
    assert stats["p95"] == pytest.approx(3.8) and stats["rms"] == pytest.approx(np.sqrt(6))
    with pytest.raises(ValueError, match="non-empty"):
        core.error_statistics([])


def test_wrist_round_independent_intrinsics_and_role_guard(tmp_path: Path) -> None:
    from scripts.DualArmLab.calibration import capture
    from scripts.DualArmLab.calibration.rounds import create_round

    template = tmp_path / "defaults"
    core.init_session(template, role="wrist", device="/dev/v4l/by-path/wrist")
    root = create_round(tmp_path / "sessions", template)
    setup = core.read_yaml(root / "setup.yaml")
    assert setup["camera_role"] == "wrist" and setup["camera_device"].endswith("/wrist")
    assert not (root / "top_intrinsics.yaml").exists() and not (root / "top_to_base.yaml").exists()
    with pytest.raises(ValueError, match="top camera"):
        workflow.extrinsics(root, root / "missing.png")
    with pytest.raises(ValueError, match="top camera"):
        capture.capture(root, "extrinsics")
    setup.update(synthetic=True, image_size=[1024, 768], fourcc="SYNTHETIC")
    core.write_yaml(root / "setup.yaml", setup, archive=True)
    k, d = cameras()
    for i, (r, t) in enumerate(poses()):
        for purpose, delta in (("intrinsics", 0), ("intrinsics_validation", 12)):
            if delta and i >= 10:
                continue
            path = write_frame(root, purpose, f"Q{i + 1:02d}", render(k, d, r, t + [0, 0, delta]), setup)
            meta = core.read_yaml(path.with_suffix(".yaml"))
            meta["camera_role"] = "wrist"
            core.write_yaml(path.with_suffix(".yaml"), meta, archive=True)
    workflow.intrinsics(root)
    current = core.read_yaml(root / "wrist_intrinsics.yaml")
    assert current["camera_role"] == "wrist" and not (root / "top_intrinsics.yaml").exists()
    assert workflow.check_intrinsics(root)["point_statistics_px"]["count"] == 50
    with pytest.raises(ValueError, match="camera role"):
        capture.check_profile({**current, "camera_role": "top"}, current)
    with pytest.raises(ValueError, match="camera role"):
        core.init_session(tmp_path / "invalid", role="unknown")


@pytest.mark.parametrize("role", ["top", "wrist"])
def test_empty_round_adopts_native_mode_and_preserves_saved_frames(tmp_path: Path, role: str) -> None:
    from scripts.DualArmLab.calibration.capture import accept_capture_mode, save_png

    root = tmp_path / role
    core.init_session(root, role=role)
    setup = core.read_yaml(root / "setup.yaml")
    with pytest.raises(ValueError, match="640×480"):
        accept_capture_mode(root, "intrinsics", setup, [1280, 720], "MJPG")
    assert core.read_yaml(root / "setup.yaml")["image_size"] == [640, 480]
    accept_capture_mode(root, "intrinsics", setup, [640, 480], "MJPG")
    save_png(root / "Q01.png", np.zeros((480, 640, 3), np.uint8))
    with pytest.raises(ValueError, match="另开一轮"):
        accept_capture_mode(root, "intrinsics", setup, [640, 480], "YUYV")
    assert core.read_yaml(root / "setup.yaml")["fourcc"] == "MJPG"


def test_camera_cannot_replace_calibrated_or_validation_mode(tmp_path: Path) -> None:
    from scripts.DualArmLab.calibration.capture import accept_capture_mode

    root = tmp_path / "locked"
    core.init_session(root)
    setup = core.read_yaml(root / "setup.yaml")
    with pytest.raises(ValueError, match="另开一轮"):
        accept_capture_mode(root, "intrinsics_validation", setup, [1920, 1080], "MJPG")
    core.write_yaml(root / "top_intrinsics.yaml", {"status": "calibrated_unvalidated"}, archive=True)
    with pytest.raises(ValueError, match="另开一轮"):
        accept_capture_mode(root, "intrinsics", setup, [1920, 1080], "MJPG")
    assert core.read_yaml(root / "setup.yaml") == setup


def test_optional_camera_bindings(tmp_path: Path) -> None:
    from scripts.DualArmLab.calibration.cameras import local_camera_paths

    source = tmp_path / "camera_ports.yaml"
    assert local_camera_paths(source) == {}
    wrist = "/dev/v4l/by-path/test-wrist-video-index0"
    top = "/dev/v4l/by-path/test-top-video-index0"
    for roles in ({"wrist": wrist}, {"top": top}, {"wrist": wrist, "top": top}):
        core.write_yaml(source, roles, archive=True)
        assert local_camera_paths(source) == roles
    for bad in ({"top": top, "wrist": top}, {"wrist": "/dev/video0"}, {"top": "abc"}, {"other": wrist}, {}):
        core.write_yaml(source, bad, archive=True)
        with pytest.raises(ValueError):
            local_camera_paths(source)
