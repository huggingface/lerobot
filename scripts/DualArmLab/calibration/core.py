"""Millimetre rigid transforms, calibrated rays, and independent validation."""

import csv
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import yaml

from .board import (
    BOARD_PATH,
    GEOMETRY,
    NOMINAL_CENTER_DISTANCE_MM,
    board_points,
    printed_center_distance,
    undistort_pixels,
)

DEFAULT_ROOT = Path.home() / "Work" / "DualArmLab" / "data" / "calibration" / "C01"
REGIONS = {"center", "left_front", "right_front", "left_back", "right_back"}
SURFACES = ("block_top", "box_rim")
VALIDATION_FIELDS = [
    "point_id",
    "surface",
    "region",
    "image",
    "u_px",
    "v_px",
    "true_x_mm",
    "true_y_mm",
    "true_z_mm",
    "reference_uncertainty_mm",
    "measurement_source",
]
OUTPUT_FIELDS = VALIDATION_FIELDS + [
    "pred_x_mm",
    "pred_y_mm",
    "pred_z_mm",
    "error_x_mm",
    "error_y_mm",
    "error_z_mm",
    "error_xy_mm",
    "error_xyz_mm",
    "error_bound_mm",
    "passed",
]


def stamp() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError("Expected mapping: " + str(path))
    return value


def write_yaml(path: Path, value: dict[str, Any], archive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not archive:
            raise FileExistsError(path)
        history = path.parent / "history"
        history.mkdir(exist_ok=True)
        path.rename(history / (path.stem + "-" + stamp() + path.suffix))
    with path.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(value, stream, allow_unicode=True, sort_keys=False)


def numeric(value: Any, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Require finite values with shape {shape}")
    return array


def rigid_fit(board_xyz_mm: Any, base_xyz_mm: Any) -> tuple[np.ndarray, np.ndarray]:
    source = np.asarray(board_xyz_mm, float)
    target = np.asarray(base_xyz_mm, float)
    if source.ndim != 2 or source.shape[1] != 3 or source.shape != target.shape or len(source) < 4:
        raise ValueError("At least four matched board/base XYZ points in millimetres required")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Fill measured base XYZ; joint angles are not XYZ")
    left = source - source.mean(0)
    right = target - target.mean(0)
    if np.linalg.matrix_rank(left) < 2 or np.linalg.matrix_rank(right) < 2:
        raise ValueError("Reference points must not be collinear")
    scale = np.linalg.norm(right) / np.linalg.norm(left)
    if not 0.95 < scale < 1.05:
        raise ValueError("Reference geometry/units mismatch; use mm and verified base XYZ")
    u, _, vt = np.linalg.svd(left.T @ right)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = target.mean(0) - rotation @ source.mean(0)
    errors = np.linalg.norm((source @ rotation.T + transform[:3, 3]) - target, axis=1)
    if errors.max() > 5:
        raise ValueError("Reference fit exceeds 5 mm; review measurements and point IDs")
    return transform, errors


def board_pose(points_px: np.ndarray, intrinsics: dict[str, Any]) -> tuple[np.ndarray, float]:
    """Board to camera in mm. Does not require or infer a robot pose."""
    k = numeric(intrinsics["camera_matrix"], (3, 3))
    d = numeric(intrinsics["distortion_coefficients"], (5,))
    uv = numeric(points_px, (5, 2))
    distance = printed_center_distance(intrinsics)
    objects = board_points(distance)
    ok, rvec, tvec = cv2.solvePnP(objects, uv, k, d, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("Board pose could not be solved")
    camera_from_board = np.eye(4)
    camera_from_board[:3, :3] = cv2.Rodrigues(rvec)[0]
    camera_from_board[:3, 3] = tvec.reshape(3)
    camera_points = objects @ camera_from_board[:3, :3].T + camera_from_board[:3, 3]
    if np.any(camera_points[:, 2] <= 0):
        raise ValueError("Board pose behind camera")
    projection = cv2.projectPoints(objects, rvec, tvec, k, d)[0].reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((projection - uv) ** 2, axis=1))))
    if rms > 2:
        raise ValueError("Board pose reprojection RMS exceeds 2 px; inspect image and intrinsics")
    if not np.isfinite(rms) or not np.isfinite(camera_from_board).all():
        raise ValueError("Nonfinite board pose")
    return camera_from_board, rms


def base_extrinsics(
    points_px: np.ndarray, intrinsics: dict[str, Any], measured_points: dict[str, list[float]]
) -> dict[str, Any]:
    camera_from_board, rms = board_pose(points_px, intrinsics)
    distance = printed_center_distance(intrinsics)
    objects = board_points(distance)
    ids = GEOMETRY["point_ids"]
    if any(name not in ids for name in measured_points):
        raise ValueError("Unknown board point ID")
    selected = [i for i, name in enumerate(ids) if name in measured_points]
    base = np.array([measured_points[ids[i]] for i in selected], float)
    base_from_board, errors = rigid_fit(objects[selected], base)
    transform = base_from_board @ np.linalg.inv(camera_from_board)
    return {
        "status": "calibrated_unvalidated",
        "units": "mm",
        "transform_convention": "p_base_mm = R_base_from_camera @ p_camera_mm + t_base_from_camera_mm",
        "T_base_from_camera": transform.tolist(),
        "T_base_from_board": base_from_board.tolist(),
        "printed_center_distance_mm": distance,
        "board_pose_reprojection_rms_px": rms,
        "base_reference_fit_errors_mm": errors.tolist(),
        "reference_points_base_mm": base.tolist(),
        "reference_point_ids": [ids[i] for i in selected],
        "physical_accuracy_verified": False,
    }


def surface_z(setup: dict[str, Any], surface: str) -> float:
    if surface not in SURFACES:
        raise ValueError("Surface must be block_top or box_rim")
    values = numeric([setup["table_z_base_mm"], setup[surface + "_height_mm"]], (2,))
    if values[1] < 0:
        raise ValueError("Height above table cannot be negative")
    return float(values.sum())


def pixel_to_base(
    uv: Any, intrinsics: dict[str, Any], extrinsics: dict[str, Any], z_base_mm: float
) -> np.ndarray:
    if (
        intrinsics.get("status") != "calibrated_unvalidated"
        or extrinsics.get("status") != "calibrated_unvalidated"
    ):
        raise ValueError("Real intrinsics and extrinsics have not been calculated")
    if printed_center_distance(intrinsics) != printed_center_distance(extrinsics):
        raise ValueError("Intrinsics/extrinsics printed board size mismatch")
    point = numeric(uv, (2,))
    width, height = intrinsics["image_size"]
    if not (0 <= point[0] < width and 0 <= point[1] < height):
        raise ValueError("Pixel outside calibrated image")
    k = numeric(intrinsics["camera_matrix"], (3, 3))
    d = numeric(intrinsics["distortion_coefficients"], (5,))
    transform = numeric(extrinsics["T_base_from_camera"], (4, 4))
    if extrinsics.get("units") != "mm" or not np.allclose(transform[3], [0, 0, 0, 1]):
        raise ValueError("Require millimetre homogeneous transform")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(
        np.linalg.det(rotation), 1
    ):
        raise ValueError("Invalid rotation")
    corrected = undistort_pixels(point, k, d)
    ray_camera = np.linalg.solve(k, np.r_[corrected, 1.0])
    # Reject a divergent inverse instead of returning an arbitrary edge ray.
    projected = cv2.projectPoints(ray_camera[None], np.zeros(3), np.zeros(3), k, d)[0].reshape(2)
    if not np.isfinite(projected).all() or np.linalg.norm(projected - point) > 0.01:
        raise ValueError("Lens model cannot invert this pixel reliably")
    ray = rotation @ ray_camera
    center = transform[:3, 3]
    z = float(numeric([z_base_mm], (1,))[0])
    if abs(ray[2]) < 1e-8:
        raise ValueError("Ray parallel to requested horizontal plane")
    distance = (z - center[2]) / ray[2]
    if distance <= 0:
        raise ValueError("Requested plane is behind the camera")
    return center + distance * ray


def validate_rows(
    rows: list[dict[str, str]], setup: dict[str, Any], intrinsics: dict[str, Any], extrinsics: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen = set()
    references = np.asarray(extrinsics["reference_points_base_mm"], float)
    for row in rows:
        if not row["point_id"].strip() or row["region"] not in REGIONS:
            raise ValueError("Require a point ID and a documented validation region")
        if not row["measurement_source"].strip():
            raise ValueError("Every validation point needs an independent measurement source")
        key = (row["point_id"], row["image"])
        if key in seen:
            raise ValueError("Duplicate validation point/frame")
        seen.add(key)
        truth = numeric([row["true_x_mm"], row["true_y_mm"], row["true_z_mm"]], (3,))
        if np.min(np.linalg.norm(references - truth, axis=1)) < 1.0:
            raise ValueError("Validation point overlaps an extrinsic calibration reference")
        uncertainty = float(numeric([row["reference_uncertainty_mm"]], (1,))[0])
        if not 0 <= uncertainty < 5:
            raise ValueError("Record nonnegative reference uncertainty below 5 mm")
        z = surface_z(setup, row["surface"])
        if abs(truth[2] - z) > max(uncertainty, 0.1):
            raise ValueError("Validation Z disagrees with the named object-height plane")
        predicted = pixel_to_base([row["u_px"], row["v_px"]], intrinsics, extrinsics, z)
        error = predicted - truth
        xy = float(np.linalg.norm(error[:2]))
        error_bound = xy + uncertainty
        result.append(
            {
                **row,
                "pred_x_mm": float(predicted[0]),
                "pred_y_mm": float(predicted[1]),
                "pred_z_mm": float(predicted[2]),
                "error_x_mm": float(error[0]),
                "error_y_mm": float(error[1]),
                "error_z_mm": float(error[2]),
                "error_xy_mm": xy,
                "error_xyz_mm": float(np.linalg.norm(error)),
                "error_bound_mm": error_bound,
                "passed": error_bound <= 5,
            }
        )
    hulls = {}
    for surface in SURFACES:
        selected = [row for row in result if row["surface"] == surface]
        if not REGIONS.issubset({row["region"] for row in selected}):
            raise ValueError("Validate center and all four surrounding regions for both heights")
        corners = np.array(
            [[row["true_x_mm"], row["true_y_mm"]] for row in selected if row["region"] != "center"],
            np.float32,
        )
        hull = cv2.convexHull(corners).reshape(-1, 2)
        if len(hull) < 4 or abs(cv2.contourArea(hull)) < 100:
            raise ValueError("Surrounding validation points must span a nondegenerate work area")
        for selected_row in selected:
            if (
                selected_row["region"] == "center"
                and cv2.pointPolygonTest(
                    hull, (float(selected_row["true_x_mm"]), float(selected_row["true_y_mm"])), False
                )
                <= 0
            ):
                raise ValueError("Validation center must lie inside surrounding reference points")
        hulls[surface] = hull.tolist()
    return result, {
        "passed": all(row["passed"] for row in result),
        "limit_mm": 5,
        "metric": "Euclidean XY error plus stated reference uncertainty",
        "max_error_xy_mm": max(row["error_xy_mm"] for row in result),
        "max_error_bound_mm": max(row["error_bound_mm"] for row in result),
        "validated_hulls_base_xy_mm": hulls,
        "xy_statistics_mm": error_statistics([r["error_xy_mm"] for r in result]),
        "xy_by_surface_mm": {
            surface: error_statistics([r["error_xy_mm"] for r in result if r["surface"] == surface])
            for surface in SURFACES
        },
        "point_count": len(result),
    }


def camera_role(record: dict[str, Any]) -> str:
    """Existing sessions were always recorded by the fixed top camera."""
    value = record.get("camera_role", "top")
    if value not in ("top", "wrist"):
        raise ValueError("Unknown camera role")
    return str(value)


def require_top(setup: dict[str, Any]) -> None:
    if camera_role(setup) != "top":
        raise ValueError("Fixed base extrinsics and mapping require the top camera")


def error_statistics(errors: list[float]) -> dict[str, Any]:
    values: np.ndarray = np.asarray(errors, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Expected a non-empty vector of finite, nonnegative errors")
    return {
        "count": int(values.size),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
        "rms": float(np.sqrt(np.mean(values**2))),
    }


def init_session(
    root: Path,
    block_height: float | None = None,
    box_height: float | None = None,
    printed_center_distance_mm: float = NOMINAL_CENTER_DISTANCE_MM,
    *,
    role: str = "top",
    device: str | None = None,
) -> None:
    role = camera_role({"camera_role": role})
    distance = printed_center_distance({"printed_center_distance_mm": printed_center_distance_mm})
    for height in (block_height, box_height):
        if height is not None and (not np.isfinite(height) or height < 0):
            raise ValueError("Surface heights must be finite and nonnegative")
    root.mkdir(parents=True, exist_ok=False)
    setup = {
        "schema_version": 1,
        "setup_id": stamp(),
        "board_id": GEOMETRY["board_id"],
        "printed_center_distance_mm": distance,
        "board_sha256": digest(BOARD_PATH),
        "units": "mm",
        "synthetic": False,
        "camera_device": device,
        "camera_role": role,
        "image_size": [640, 480],
        "fourcc": "YUYV",
        "fps": 30,
        "table_z_base_mm": None,
        "block_top_height_mm": block_height,
        "box_rim_height_mm": box_height,
        "base_xyz_source": None,
        "same_fixed_setup_confirmed": False,
    }
    write_yaml(root / "setup.yaml", setup)
    write_yaml(
        root / f"{role}_intrinsics.yaml",
        {"status": "not_calibrated", "camera_matrix": None, "distortion_coefficients": None},
    )
    if role == "wrist":
        (root / "README.txt").write_text(
            "腕摄内参独立采集。腕摄随工具运动，不能使用固定主摄的基座外参。手眼变换另行标定。\n",
            encoding="utf-8",
        )
        return
    write_yaml(
        root / "top_to_base.yaml", {"status": "not_calibrated", "units": "mm", "T_base_from_camera": None}
    )
    with (root / "base_points.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["point_id", "base_x_mm", "base_y_mm", "base_z_mm"])
        writer.writerows([[name, "", "", ""] for name in GEOMETRY["point_ids"]])
    with (root / "validation_input.csv").open("x", newline="", encoding="utf-8") as stream:
        validation_writer = csv.DictWriter(stream, fieldnames=VALIDATION_FIELDS)
        validation_writer.writeheader()
        for surface in SURFACES:
            for region in ["center", "left_front", "right_front", "left_back", "right_back"]:
                validation_writer.writerow(
                    {"point_id": surface + "_" + region, "surface": surface, "region": region}
                )
    with (root / "validation.csv").open("x", newline="", encoding="utf-8") as stream:
        csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS).writeheader()
    (root / "README.txt").write_text(
        "待实测：YAML中not_calibrated是空模板，不是有效标定。\n填写台面基座Z、独立基座XYZ参考和真实图像后求解。仅内参不足以驱动机械臂。\n",
        encoding="utf-8",
    )


def image_directory(root: Path, purpose: str) -> Path:
    """Keep legacy sessions readable; each new round has Q images at its top level."""
    folders = {
        "intrinsics": "",
        "intrinsics_validation": "独立检查",
        "extrinsics": "外参采图",
        "validation": "定位验证",
        "objects": "物体采图",
    }
    if purpose not in folders:
        raise ValueError("Unknown image purpose")
    if read_yaml(root / "setup.yaml").get("image_layout") == "numbered_round":
        return root / folders[purpose]
    return root / "images" / purpose


def transform_in_meters(extrinsics: dict[str, Any]) -> np.ndarray:
    """Convert C01 mm translation to the team's metre-based T_base_camera convention.

    This only converts units; callers must still check real validation and provenance.
    """
    if extrinsics.get("units") != "mm":
        raise ValueError("Expected millimetre C01 extrinsics; do not convert twice")
    transform = numeric(extrinsics["T_base_from_camera"], (4, 4)).copy()
    rotation = transform[:3, :3]
    if (
        not np.allclose(transform[3], [0, 0, 0, 1])
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(rotation), 1)
    ):
        raise ValueError("Invalid rigid transform")
    transform[:3, 3] /= 1000.0
    return transform
