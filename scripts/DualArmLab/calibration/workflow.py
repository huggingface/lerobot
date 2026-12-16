"""C01 intrinsics, base extrinsics, height-specific mapping and held-out validation."""

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .board import (
    BOARD_PATH,
    GEOMETRY,
    NOMINAL_CENTER_DISTANCE_MM,
    board_points,
    detect_board,
    draw_detection,
    printed_center_distance,
)
from .capture import check_profile, image_record, save_png
from .core import (
    OUTPUT_FIELDS,
    base_extrinsics,
    camera_role,
    digest,
    error_statistics,
    image_directory,
    pixel_to_base,
    read_yaml,
    require_top,
    stamp,
    surface_z,
    transform_in_meters,
    validate_rows,
    write_yaml,
)


def fit_intrinsic_points(
    points: list[np.ndarray],
    size: tuple[int, int],
    printed_center_distance_mm: float = NOMINAL_CENTER_DISTANCE_MM,
) -> dict[str, Any]:
    if len(points) < 20:
        raise ValueError("Require at least 20 accepted views; capture 30-40 varied positions/tilts")
    return _estimate_intrinsics(points, size, printed_center_distance_mm)


def _estimate_intrinsics(
    points: list[np.ndarray], size: tuple[int, int], printed_center_distance_mm: float
) -> dict[str, Any]:
    distance = printed_center_distance({"printed_center_distance_mm": printed_center_distance_mm})
    observations = [np.asarray(p, np.float32).reshape(5, 2) for p in points]
    if not all(np.isfinite(p).all() for p in observations):
        raise ValueError("Nonfinite image points")
    if np.any(np.ptp(np.asarray([p.mean(0) for p in observations]), axis=0) < np.asarray(size) * 0.12):
        raise ValueError("Spread the board across image positions, not only one location")
    objects: list[np.ndarray] = [board_points(distance).astype(np.float32) for _ in observations]
    # A homography-only starting estimate can converge to a different local
    # minimum near the image edge. Compare two starts on identical observations.
    width, height = size
    f = max(size) * 0.65
    guess = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
    solutions = []
    for initial in (None, guess):
        flags = cv2.CALIB_USE_QR | cv2.CALIB_FIX_K3
        if initial is not None:
            flags |= cv2.CALIB_USE_INTRINSIC_GUESS
        try:
            solution = cv2.calibrateCameraExtended(
                objects,
                observations,
                size,
                initial,
                None,
                flags=flags,
                criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 150, 1e-9),
            )
        except cv2.error:
            continue
        if np.isfinite(solution[0]):
            solutions.append(solution)
    if not solutions:
        raise ValueError("Could not estimate intrinsics; check image clarity and pose diversity")
    rms, k, d, rvecs, tvecs, std, _, errors = min(solutions, key=lambda item: item[0])
    if not np.isfinite(k).all() or not np.isfinite(d).all() or not np.isfinite(rms):
        raise ValueError("Nonfinite intrinsics")
    if not (
        0.15 * width < k[0, 0] < 10 * width
        and 0.15 * width < k[1, 1] < 10 * width
        and 0 < k[0, 2] < width
        and 0 < k[1, 2] < height
    ):
        raise ValueError("Unstable intrinsic fit; review image coverage and detector")
    normals = np.array([cv2.Rodrigues(r)[0][:, 2] for r in rvecs])
    span = float(np.degrees(np.arccos(np.clip(normals @ normals.T, -1, 1))).max())
    if span < 12 or any(t[2, 0] <= 0 for t in tvecs):
        raise ValueError("Insufficient view tilt or invalid board poses")
    return {
        "status": "calibrated_unvalidated",
        "printed_center_distance_mm": distance,
        "camera_matrix": k.tolist(),
        "distortion_coefficients": d.reshape(5).tolist(),
        "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
        "k3_fixed_zero": True,
        "rms_px": float(rms),
        "per_view_rms_px": errors.reshape(-1).tolist(),
        "std_intrinsics": std.reshape(-1).tolist(),
        "tilt_span_degrees": span,
        "physical_accuracy_verified": False,
    }


def intrinsics(root: Path) -> None:
    setup = read_yaml(root / "setup.yaml")
    distance = printed_center_distance(setup)
    files = sorted(image_directory(root, "intrinsics").glob("*.png"))
    report = root / "reports" / ("intrinsics-" + stamp())
    report.mkdir(parents=True)
    profile = None
    hashes: dict[Path, str] = {}
    history = []
    counts = []
    k = d = None
    # Two or three passes may recover edge views rejected by the initial
    # distorted homography. Every final view must pass the original checks.
    for step in range(4):
        detections = []
        accepted = []
        accepted_hashes = []
        audit = []
        for path in files:
            image, meta = image_record(root, path)
            if meta.get("purpose") != "intrinsics":
                raise ValueError("Intrinsic fitting requires dedicated intrinsic images")
            if step == 0:
                if meta["image_sha256"] in hashes.values():
                    raise ValueError("Duplicate intrinsic image")
                hashes[path] = meta["image_sha256"]
            elif hashes[path] != meta["image_sha256"]:
                raise ValueError("Image changed during calibration")
            if profile is None:
                profile = meta
            else:
                check_profile(meta, profile)
            detection = detect_board(image, k, d)
            audit.append(
                {"image": str(path), "accepted": bool(detection["found"]), "reason": detection.get("reason")}
            )
            if step == 3:
                save_png(report / path.name, draw_detection(image, detection))
            if detection["found"]:
                detections.append(detection["points"])
                accepted.append(str(path.relative_to(root)))
                accepted_hashes.append(meta["image_sha256"])
        counts.append(len(accepted))
        audit_name = "detections.yaml" if step == 3 else f"pass-{step + 1}.yaml"
        write_yaml(report / audit_name, {"rows": audit})
        if step == 3:
            result = fit_intrinsic_points(detections, tuple(setup["image_size"]), distance)
        else:
            # A smaller provisional set may only aid detection, never be published.
            if len(files) < 20 or len(detections) < 10:
                write_yaml(report / "detections.yaml", {"rows": audit})
                raise ValueError(
                    f"Only {len(accepted)}/{len(files)} views detected; require 20 final views. See {report}"
                )
            result = _estimate_intrinsics(detections, tuple(setup["image_size"]), distance)
        history.append(result["rms_px"])
        k = np.array(result["camera_matrix"])
        d = np.array(result["distortion_coefficients"])
    assert profile is not None
    result.update(
        {
            key: profile[key]
            for key in ["camera_identity", "image_size", "fourcc", "setup_id", "board_sha256", "synthetic"]
        }
    )
    result.update(
        created_at=stamp(),
        accepted_images=accepted,
        accepted_image_sha256=accepted_hashes,
        board_id=GEOMETRY["board_id"],
        units="pixel",
        refinement_rms_history_px=history,
        accepted_counts_by_pass=counts,
        detection_report=str(report.relative_to(root)),
        board_center_range_px=np.array(
            [np.min(np.asarray(detections)[:, 2], axis=0), np.max(np.asarray(detections)[:, 2], axis=0)]
        ).tolist(),
        opencv_version=cv2.__version__,
    )
    role = camera_role(setup)
    result["camera_role"] = role
    destination = root / f"{role}_intrinsics.yaml"
    write_yaml(destination, result, archive=True)
    print("Saved:", destination, "RMS px:", result["rms_px"], "(not physical accuracy)")


def extrinsics(root: Path, image_path: Path) -> None:
    setup = read_yaml(root / "setup.yaml")
    require_top(setup)
    if (
        not str(setup.get("base_xyz_source") or "").strip()
        or setup.get("same_fixed_setup_confirmed") is not True
    ):
        raise ValueError("Record verified base XYZ source and confirm fixed setup in setup.yaml")
    intr = read_yaml(root / "top_intrinsics.yaml")
    if intr.get("status") != "calibrated_unvalidated":
        raise ValueError("Calibrate intrinsics first")
    image, meta = image_record(root, image_path)
    check_profile(meta, intr)
    if meta.get("purpose") != "extrinsics":
        raise ValueError("Capture a dedicated extrinsics image with board in the measured fixed pose")
    detection = detect_board(
        image, np.array(intr["camera_matrix"]), np.array(intr["distortion_coefficients"])
    )
    if not detection["found"]:
        raise ValueError(detection["reason"])
    with (root / "base_points.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    measured = read_base_points(rows)
    result = base_extrinsics(detection["points"], intr, measured)
    result.update(
        intrinsics_sha256=digest(root / "top_intrinsics.yaml"),
        created_at=stamp(),
        base_points_sha256=digest(root / "base_points.csv"),
        image=str(image_path.resolve().relative_to(root.resolve())),
        image_sha256=meta["image_sha256"],
        setup_id=setup["setup_id"],
        board_sha256=digest(BOARD_PATH),
        synthetic=setup["synthetic"],
        base_xyz_source=setup["base_xyz_source"],
    )
    result["team_interface"] = {
        "T_base_camera": transform_in_meters(result).tolist(),
        "translation_units": "m",
    }
    write_yaml(root / "top_to_base.yaml", result, archive=True)
    report = root / "reports" / ("extrinsics-" + stamp())
    report.mkdir(parents=True)
    save_png(report / "detection.png", draw_detection(image, detection))
    print("Saved:", root / "top_to_base.yaml", "independent validation still required")


def models(root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    setup = read_yaml(root / "setup.yaml")
    intr = read_yaml(root / "top_intrinsics.yaml")
    require_top(setup)
    require_top(intr)
    ext = read_yaml(root / "top_to_base.yaml")
    if intr.get("status") != "calibrated_unvalidated" or ext.get("status") != "calibrated_unvalidated":
        raise ValueError("Intrinsics/extrinsics are still pending")
    if setup.get("same_fixed_setup_confirmed") is not True:
        raise ValueError("Confirm current fixed setup")
    if ext["intrinsics_sha256"] != digest(root / "top_intrinsics.yaml"):
        raise ValueError("Intrinsics changed; repeat extrinsics and validation")
    if any(
        m["setup_id"] != setup["setup_id"]
        or m["board_sha256"] != digest(BOARD_PATH)
        or m["synthetic"] != setup["synthetic"]
        for m in [intr, ext]
    ):
        raise ValueError("Setup, board, or data type changed")
    if any(printed_center_distance(m) != printed_center_distance(setup) for m in (intr, ext)):
        raise ValueError("Printed board size changed; use matching images and repeat calibration/validation")
    if ext.get("base_points_sha256") != digest(root / "base_points.csv"):
        raise ValueError("Base reference points changed; repeat extrinsics and validation")
    if ext["base_xyz_source"] != setup.get("base_xyz_source"):
        raise ValueError("Base reference source changed; repeat extrinsics and validation")
    return setup, intr, ext


def evaluate_validation(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Check raw held-out observations without touching the source round."""
    setup, intr, ext = models(root)
    with (root / "validation_input.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    image_hashes = {}
    for row in rows:
        path = root / row["image"]
        _, meta = image_record(root, path)
        check_profile(meta, intr)
        if (
            meta.get("purpose") != "validation"
            or meta["image_sha256"] == ext["image_sha256"]
            or meta["image_sha256"] in intr.get("accepted_image_sha256", [])
        ):
            raise ValueError("Use held-out validation images, not extrinsic fitting images")
        image_hashes[row["image"]] = meta["image_sha256"]
    output, summary = validate_rows(rows, setup, intr, ext)
    summary.update(
        intrinsics_sha256=digest(root / "top_intrinsics.yaml"),
        extrinsics_sha256=digest(root / "top_to_base.yaml"),
        setup_sha256=digest(root / "setup.yaml"),
        input_sha256=digest(root / "validation_input.csv"),
        image_sha256=image_hashes,
        synthetic=setup["synthetic"],
    )
    return output, summary


def validate(root: Path) -> dict[str, Any]:
    output, summary = evaluate_validation(root)
    destination = root / "validation.csv"
    if destination.exists():
        history = root / "history"
        history.mkdir(exist_ok=True)
        destination.rename(history / ("validation-" + stamp() + ".csv"))
    with destination.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(output)
    write_yaml(root / "validation_summary.yaml", summary, archive=True)
    print(root / "validation.csv", "passed:", summary["passed"])
    return summary


def map_pixel(root: Path, image_path: Path, uv: list[float], surface: str, preview: bool) -> dict[str, Any]:
    setup, intr, ext = models(root)
    _, meta = image_record(root, image_path)
    check_profile(meta, intr)
    xyz = pixel_to_base(uv, intr, ext, surface_z(setup, surface))
    verified = False
    if not preview:
        report = read_yaml(root / "validation_summary.yaml")
        if not report["passed"] or report["synthetic"]:
            raise ValueError("No passing real validation; --preview is calculation-only")
        for key, file in [
            ("intrinsics_sha256", "top_intrinsics.yaml"),
            ("extrinsics_sha256", "top_to_base.yaml"),
            ("setup_sha256", "setup.yaml"),
            ("input_sha256", "validation_input.csv"),
        ]:
            if report[key] != digest(root / file):
                raise ValueError("Calibration/setup/validation input changed since validation")
        hull = np.asarray(report["validated_hulls_base_xy_mm"][surface], np.float32)
        if cv2.pointPolygonTest(hull, (float(xyz[0]), float(xyz[1])), False) < 0:
            raise ValueError("Point outside independently validated work area")
        verified = True
    return {
        "surface": surface,
        "pixel_uv": uv,
        "base_xyz_mm": xyz.tolist(),
        "validated_for_this_surface": verified,
        "synthetic": setup["synthetic"],
        "robot_command": False,
        "note": "Position only; grasp pose, trajectory and collision checks are separate",
    }


def read_base_points(rows: list[dict[str, str]]) -> dict[str, list[float]]:
    """Allow unmeasured template rows, but reject partial or duplicate references."""
    measured: dict[str, list[float]] = {}
    seen = set()
    for row in rows:
        name = row["point_id"]
        if name in seen or name not in GEOMETRY["point_ids"]:
            raise ValueError("Unknown or duplicate base reference ID")
        seen.add(name)
        values = [row[key].strip() for key in ("base_x_mm", "base_y_mm", "base_z_mm")]
        if not any(values):
            continue
        if not all(values):
            raise ValueError("Partially filled base XYZ row: " + name)
        measured[name] = [float(value) for value in values]
    if len(measured) < 4:
        raise ValueError("At least four measured base XYZ reference points are required")
    return measured


def check_intrinsics(root: Path, intrinsics_path: Path | None = None) -> dict[str, Any]:
    """Inspect held-out images with fixed K/D; fit only a new board pose per image."""
    role = camera_role(read_yaml(root / "setup.yaml"))
    intrinsics_path = (intrinsics_path or root / f"{role}_intrinsics.yaml").expanduser().resolve()
    intr = read_yaml(intrinsics_path)
    if intr.get("status") != "calibrated_unvalidated":
        raise ValueError("Calibrate intrinsics first")
    k, d = np.asarray(intr["camera_matrix"]), np.asarray(intr["distortion_coefficients"])
    objects = board_points(printed_center_distance(intr))
    report = root / "reports" / ("intrinsics-check-" + stamp())
    report.mkdir(parents=True)
    rows = []
    if camera_role(intr) != role:
        raise ValueError("Independent check requires the same camera role")
    point_errors: list[float] = []
    hashes = set(intr["accepted_image_sha256"])
    for path in sorted(image_directory(root, "intrinsics_validation").glob("*.png")):
        image, meta = image_record(root, path)
        check_profile(meta, intr)
        if meta["purpose"] != "intrinsics_validation" or meta["image_sha256"] in hashes:
            raise ValueError("Use unique held-out images not used for intrinsic fitting")
        hashes.add(meta["image_sha256"])
        detection = detect_board(image, k, d)
        save_png(report / path.name, draw_detection(image, detection))
        row = {
            "image": str(path.relative_to(root)),
            "image_sha256": meta["image_sha256"],
            "accepted": False,
            "reason": detection.get("reason"),
        }
        if detection["found"]:
            ok, rvec, tvec = cv2.solvePnP(objects, detection["points"], k, d)
            if ok and np.all((objects @ cv2.Rodrigues(rvec)[0].T + tvec.reshape(3))[:, 2] > 0):
                projected = cv2.projectPoints(objects, rvec, tvec, k, d)[0].reshape(-1, 2)
                error = np.linalg.norm(projected - detection["points"], axis=1)
                point_errors.extend(error.tolist())
                row.update(
                    accepted=True,
                    rms_px=float(np.sqrt(np.mean(error**2))),
                    max_error_px=float(error.max()),
                    reason=None,
                )
            else:
                row["reason"] = "Invalid held-out board pose"
        rows.append(row)
    accepted = [row for row in rows if row["accepted"]]
    result = {
        "status": "diagnostic_only",
        "camera_role": role,
        "point_statistics_px": error_statistics(point_errors) if point_errors else None,
        "accepted_count": len(accepted),
        "rows": rows,
        "intrinsics_sha256": digest(intrinsics_path),
        "intrinsics_file": str(intrinsics_path),
        "synthetic": intr["synthetic"],
        "physical_accuracy_verified": False,
        "note": "K/D are fixed; per-image PnP poses are fitted. This is not mm accuracy or an independent pose test.",
    }
    write_yaml(report / "held_out_intrinsics.yaml", result)
    if len(accepted) < 10:
        raise ValueError("Require at least 10 accepted held-out intrinsic views; see " + str(report))
    print("Saved held-out intrinsic diagnostics:", report)
    print("Point errors (px):", result["point_statistics_px"])
    return result
