"""Reproducible synthetic workflow. No camera, motor, or physical-accuracy claims."""

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import board, core, workflow
from .capture import save_png


def render(
    k: np.ndarray,
    d: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    marker_id: int = 7,
    marker: bool = True,
) -> np.ndarray:
    factor = 2
    image: np.ndarray = np.full((768 * factor, 1024 * factor), 255, np.uint8)
    scaled = k.copy()
    scaled[:2] *= factor
    rvec = cv2.Rodrigues(rotation)[0]

    def polygon(xyz: np.ndarray, color: int) -> None:
        points = cv2.projectPoints(np.asarray(xyz, float), rvec, translation, scaled, d)[0]
        cv2.fillPoly(image, [np.rint(points).astype(np.int32)], color, lineType=cv2.LINE_AA)

    angles = np.linspace(0, 2 * np.pi, 361)
    for center in board.board_points():
        for radius, color in zip(board.EDGE_RADII_MM, [0, 255] * 3, strict=True):
            polygon(
                center
                + np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.zeros_like(angles)]),
                color,
            )
        for dx, dy in [(4.0, 0.5), (0.5, 4.0)]:
            polygon(center + np.array([[-dx, -dy, 0], [dx, -dy, 0], [dx, dy, 0], [-dx, dy, 0]]), 0)
    if marker:
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        pixels = cv2.aruco.generateImageMarker(dictionary, marker_id, 6)
        x, y = board.GEOMETRY["marker"]["corners_xy_mm"][0]
        cell = board.GEOMETRY["marker"]["side_mm"] / 6
        for row in range(6):
            for col in range(6):
                if pixels[row, col] == 0:
                    left, top = x + col * cell, y - row * cell
                    polygon(
                        np.array(
                            [
                                [left, top, 0],
                                [left + cell, top, 0],
                                [left + cell, top - cell, 0],
                                [left, top - cell, 0],
                            ]
                        ),
                        0,
                    )
    return cv2.resize(image, (1024, 768), interpolation=cv2.INTER_AREA)


def cameras() -> tuple[np.ndarray, np.ndarray]:
    return np.array([[850.0, 0, 512], [0, 820, 384], [0, 0, 1]]), np.array(
        [-0.06, 0.01, 0.0004, -0.0006, 0.0]
    )


def poses() -> list[tuple[np.ndarray, np.ndarray]]:
    result = []
    for index, (v, u) in enumerate(
        (v, u) for v in [240, 312, 384, 456, 528] for u in [260, 385, 510, 635, 760]
    ):
        delta = cv2.Rodrigues(
            np.array([0.30 * np.sin(index * 0.8), 0.32 * np.cos(index * 1.2), 0.15 * np.sin(index)])
        )[0]
        rotation = delta @ np.diag([1.0, -1, -1])
        z = 410 + 30 * np.sin(index * 0.7)
        result.append((rotation, np.array([(u - 512) * z / 850, (v - 384) * z / 820, z])))
    return result


def write_frame(root: Path, purpose: str, name: str, image: np.ndarray, setup: dict) -> Path:
    path = root / "images" / purpose / (name + ".png")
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


def run_self_test(root: Path) -> dict[str, Any]:
    """Write a new synthetic session and exercise detection through two-height validation."""
    root = root.expanduser().resolve()
    if root == core.DEFAULT_ROOT.resolve() or root.is_relative_to(core.DEFAULT_ROOT.resolve()):
        raise ValueError("Self-test output must not be the personal C01 directory")
    if any((p / ".git").exists() for p in [root, *root.parents]):
        raise ValueError("Self-test output must be outside the Git repository")
    core.init_session(root, 12, 48)
    setup = core.read_yaml(root / "setup.yaml")
    setup.update(
        synthetic=True,
        image_size=[1024, 768],
        fourcc="SYNTHETIC",
        table_z_base_mm=0.0,
        base_xyz_source="Synthetic known world frame",
        same_fixed_setup_confirmed=True,
    )
    core.write_yaml(root / "setup.yaml", setup, archive=True)
    k, d = cameras()
    for index, (r, t) in enumerate(poses()):
        write_frame(root, "intrinsics", str(index), render(k, d, r, t), setup)
    workflow.intrinsics(root)
    for index, (r, t) in enumerate(poses()[::2]):
        write_frame(root, "intrinsics_validation", str(index), render(k, d, r, t + [4, 3, 15]), setup)
    held_out = workflow.check_intrinsics(root)
    base_from_camera = np.eye(4)
    base_from_camera[:3, :3] = np.diag([1.0, -1, -1])
    base_from_camera[:3, 3] = [200, -50, 500]
    base_from_board = np.eye(4)
    base_from_board[:3, 3] = [200, -50, 40]
    camera_from_board = np.linalg.inv(base_from_camera) @ base_from_board
    image = write_frame(
        root, "extrinsics", "board", render(k, d, camera_from_board[:3, :3], camera_from_board[:3, 3]), setup
    )
    with (root / "base_points.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["point_id", "base_x_mm", "base_y_mm", "base_z_mm"])
        for name, p in zip(board.GEOMETRY["point_ids"], board.board_points() + [200, -50, 40], strict=True):
            writer.writerow([name, *p])
    workflow.extrinsics(root, image)
    regions = {
        "center": [200, -50],
        "left_front": [140, -110],
        "right_front": [260, -110],
        "left_back": [140, 10],
        "right_back": [260, 10],
    }
    camera_from_base = np.linalg.inv(base_from_camera)
    rows: list[dict[str, Any]] = []
    for surface in core.SURFACES:
        canvas: np.ndarray = np.full((768, 1024, 3), 230, np.uint8)
        path = root / "images/validation" / (surface + ".png")
        for region, xy in regions.items():
            truth = np.array([*xy, core.surface_z(setup, surface)])
            camera = camera_from_base[:3, :3] @ truth + camera_from_base[:3, 3]
            uv = cv2.projectPoints(camera[None], np.zeros(3), np.zeros(3), k, d)[0].reshape(2)
            cv2.drawMarker(canvas, tuple(np.rint(uv).astype(int)), (0, 0, 0), cv2.MARKER_CROSS, 15, 1)
            rows.append(
                {
                    "point_id": surface + "_" + region,
                    "surface": surface,
                    "region": region,
                    "image": str(path.relative_to(root)),
                    "u_px": float(uv[0]),
                    "v_px": float(uv[1]),
                    "true_x_mm": float(truth[0]),
                    "true_y_mm": float(truth[1]),
                    "true_z_mm": float(truth[2]),
                    "reference_uncertainty_mm": 0.2,
                    "measurement_source": "Synthetic independent known reference",
                }
            )
        write_frame(root, "validation", surface, canvas, setup)
    with (root / "validation_input.csv").open("w", newline="") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=core.VALIDATION_FIELDS)
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    result = workflow.validate(root)
    if not result["passed"]:
        raise ValueError("Synthetic end-to-end validation failed")
    first = rows[0]
    preview = workflow.map_pixel(
        root, root / first["image"], [first["u_px"], first["v_px"]], first["surface"], True
    )
    try:
        workflow.map_pixel(
            root, root / first["image"], [first["u_px"], first["v_px"]], first["surface"], False
        )
    except ValueError as exc:
        if "real validation" not in str(exc):
            raise
    else:
        raise RuntimeError("Synthetic validation must not authorize real mapping")
    result.update(
        physical_accuracy_verified=False,
        held_out_intrinsic_views=held_out["accepted_count"],
        sample_preview=preview,
        hardware_opened=False,
    )
    core.write_yaml(root / "self_test_summary.yaml", result)
    return result
