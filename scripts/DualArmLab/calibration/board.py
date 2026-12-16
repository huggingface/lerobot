"""Five-ring C01 board detection with mandatory ArUco orientation."""

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BOARD_PATH = Path(__file__).resolve().parents[3] / "configs/DualArmLab/calibration_board.json"
GEOMETRY = json.loads(BOARD_PATH.read_text(encoding="utf-8"))
OBJECT_POINTS = np.asarray(GEOMETRY["points_mm"], np.float64)
NOMINAL_CENTER_DISTANCE_MM = float(np.linalg.norm(OBJECT_POINTS[1] - OBJECT_POINTS[0]))
EDGE_RADII_MM = sorted(
    [r + s * GEOMETRY["stroke_mm"] / 2 for r in GEOMETRY["ring_centerline_radii_mm"] for s in (-1, 1)],
    reverse=True,
)


def printed_center_distance(record: dict[str, Any]) -> float:
    """Uniform print size; legacy records without this field use the nominal board."""
    value = record.get("printed_center_distance_mm", NOMINAL_CENTER_DISTANCE_MM)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
        raise ValueError("printed_center_distance_mm must be finite and positive")
    return float(value)


def board_points(printed_center_distance_mm: float = NOMINAL_CENTER_DISTANCE_MM) -> np.ndarray:
    """Metric object points; the image detector uses scale-invariant nominal geometry."""
    distance = printed_center_distance({"printed_center_distance_mm": printed_center_distance_mm})
    return OBJECT_POINTS * (distance / NOMINAL_CENTER_DISTANCE_MM)


def ellipse_conic(points: np.ndarray) -> tuple[np.ndarray, tuple]:
    points = np.asarray(points, np.float32).reshape(-1, 1, 2)
    if len(points) < 12:
        raise ValueError("Too few contour samples")
    ellipse = cv2.fitEllipse(points)
    center, axes, degrees = ellipse
    if min(axes) < 5 or min(axes) / max(axes) < 0.25:
        raise ValueError("Ellipse too small or too oblique")
    angle = np.deg2rad(degrees)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    quad = rotation @ np.diag(1 / (np.asarray(axes) / 2) ** 2) @ rotation.T
    center = np.asarray(center)
    conic = np.empty((3, 3))
    conic[:2, :2] = quad
    conic[:2, 2] = conic[2, :2] = -quad @ center
    conic[2, 2] = center @ quad @ center - 1
    return conic, ellipse


def center_from_conics(outer: np.ndarray, inner: np.ndarray) -> tuple[np.ndarray, float]:
    values, vectors = np.linalg.eig(np.linalg.solve(outer, inner))
    if np.max(np.abs(values.imag)) > 0.02 * np.max(np.abs(values.real)):
        raise ValueError("Conic pair has complex eigenvalues")
    values, vectors = values.real, vectors.real
    choices = []
    for singleton in range(3):
        pair = [i for i in range(3) if i != singleton]
        mean = np.mean(values[pair])
        if abs(mean) < 1e-10:
            continue
        error = abs(values[pair[0]] - values[pair[1]]) / abs(mean)
        ratio = values[singleton] / mean
        # Selected contours are inner boundaries well separated from the outer.
        if 0.03 < ratio < 0.75 and error < 0.18:
            v = vectors[:, singleton]
            if abs(v[2]) > 1e-10:
                choices.append((error, v[:2] / v[2], ratio))
    if not choices:
        raise ValueError("No reliable concentric conic pencil")
    error, point, ratio = min(choices, key=lambda row: row[0])
    return point, float(ratio)


def undistort_pixels(points: np.ndarray, k: np.ndarray, d: np.ndarray | None) -> np.ndarray:
    """Iterate to subpixel precision even where radial distortion is strong."""
    uv = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 1, 2)
    corrected = cv2.undistortPointsIter(
        uv, k, d, None, k, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-8)
    )
    return corrected.reshape(points.shape)


def ring_center(
    contours: list[np.ndarray], k: np.ndarray | None = None, d: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    prepared = []
    for contour in contours:
        pts = np.asarray(contour, np.float32).reshape(-1, 1, 2)
        if k is not None:
            pts = undistort_pixels(pts, k, d)
        prepared.append(pts)
    # Normalize coordinates to condition the 3x3 conic eigenproblem.
    origin = prepared[0].reshape(-1, 2).mean(0)
    scale = float(np.max(np.ptp(prepared[0].reshape(-1, 2), axis=0)))
    conics = []
    for pts in prepared:
        # fitEllipse requires pixel-sized axes for validation; normalization is
        # applied to the fitted conic afterwards, not to the contour itself.
        c, _ = ellipse_conic(pts)
        normalizer = np.array([[scale, 0, origin[0]], [0, scale, origin[1]], [0, 0, 1.0]])
        conics.append(normalizer.T @ c @ normalizer)
    candidates = []
    # Boundary radii come from the public board geometry (18, 16, 13, 11, 8, 6 mm).
    expected = {i: (EDGE_RADII_MM[i] / EDGE_RADII_MM[0]) ** 2 for i in (2, 3, 4, 5)}
    for index, radius_ratio in expected.items():
        try:
            point, ratio = center_from_conics(conics[0], conics[index])
            if abs(ratio - radius_ratio) < 0.10:
                candidates.append(point * scale + origin)
        except (ValueError, np.linalg.LinAlgError):
            continue
    if len(candidates) < 3:
        raise ValueError("Ring ratios inconsistent with generated board")
    center = np.median(candidates, axis=0)
    spread = float(np.max(np.linalg.norm(candidates - center, axis=1)))
    if spread > max(1.2, 0.012 * scale):
        raise ValueError("Concentric-center estimates disagree")
    if k is not None:
        normalized = np.linalg.solve(k, np.r_[center, 1.0])
        center = cv2.projectPoints(normalized.reshape(1, 3), np.zeros(3), np.zeros(3), k, d)[0].reshape(2)
    return center.astype(np.float64), spread


def marker_corners(image: np.ndarray) -> np.ndarray:
    marker = GEOMETRY["marker"]
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, marker["dictionary"]))
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    uv = None
    for scale in (1.0, 2.0):
        candidate = (
            image
            if scale == 1
            else cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        )
        corners, ids, _ = detector.detectMarkers(candidate)
        values = [] if ids is None else ids.reshape(-1).tolist()
        matches = [i for i, ident in enumerate(values) if ident == marker["id"]]
        if len(matches) > 1:
            raise ValueError("Duplicate direction markers")
        if len(matches) == 1:
            uv = np.asarray(corners[matches[0]], np.float32).reshape(4, 2) / scale
            break
    if uv is None:
        raise ValueError(f"Require one ArUco ID {marker['id']}; found none")
    if np.min(np.linalg.norm(np.roll(uv, -1, axis=0) - uv, axis=1)) < 12:
        raise ValueError("Direction marker too small; move closer or increase resolution")
    return uv


def order_points(points: np.ndarray, marker_uv: np.ndarray) -> tuple[np.ndarray, float]:
    points = np.asarray(points, np.float32).reshape(-1, 2)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise ValueError("Require five finite ring centers")
    model = OBJECT_POINTS[:, :2].astype(np.float32)
    model_hull = cv2.convexHull(model, returnPoints=False).reshape(-1)
    image_hull = cv2.convexHull(points, returnPoints=False).reshape(-1)
    if len(model_hull) != 4 or len(image_hull) != 4:
        raise ValueError("Five-ring board must have four hull vertices")
    inner = next(i for i in range(5) if i not in image_hull)
    candidates = []
    marker_xy = np.asarray(GEOMETRY["marker"]["corners_xy_mm"], np.float32)
    for direction in (image_hull, image_hull[::-1]):
        for shift in range(4):
            indices: np.ndarray = np.empty(5, int)
            indices[model_hull] = np.roll(direction, shift)
            indices[2] = inner
            arranged = points[indices]
            homography, _ = cv2.findHomography(model, arranged, method=0)
            if homography is None:
                continue
            error = np.linalg.norm(cv2.perspectiveTransform(model[None], homography)[0] - arranged, axis=1)
            if error.max() > max(1.5, 0.006 * np.linalg.norm(np.ptp(points, axis=0))):
                continue
            predicted_marker = cv2.perspectiveTransform(marker_xy[None], homography)[0]
            marker_error = float(np.linalg.norm(predicted_marker - marker_uv, axis=1).max())
            candidates.append((marker_error, indices))
    candidates.sort(key=lambda row: row[0])
    marker_side = float(np.linalg.norm(np.roll(marker_uv, -1, axis=0) - marker_uv, axis=1).mean())
    tolerance = max(3.0, 0.30 * marker_side)
    if not candidates or candidates[0][0] > tolerance:
        raise ValueError("ArUco orientation/placement disagrees with five-ring geometry")
    if len(candidates) > 1 and candidates[1][0] < tolerance:
        raise ValueError("Ambiguous board direction")
    return candidates[0][1], candidates[0][0]


def detect_board(
    image: np.ndarray, k: np.ndarray | None = None, d: np.ndarray | None = None
) -> dict[str, Any]:
    if image is None or image.dtype != np.uint8:
        raise ValueError("Require uint8 image")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    try:
        marker_uv = marker_corners(gray)
    except ValueError as exc:
        return {"found": False, "reason": str(exc)}
    blur = cv2.GaussianBlur(gray, (3, 3), 0.6)
    thresholds = [
        cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1],
        cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 7),
    ]
    failures = []
    for binary in thresholds:
        contours, tree = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        if tree is None:
            continue
        tree = tree[0]
        centers: list[np.ndarray] = []
        groups: list[list[np.ndarray]] = []
        for index, contour in enumerate(contours):
            if abs(cv2.contourArea(contour)) < 300:
                continue
            chain = [index]
            while tree[chain[-1]][2] != -1 and len(chain) < 6:
                child = tree[chain[-1]][2]
                if tree[child][0] != -1:
                    break
                chain.append(child)
            if len(chain) != 6:
                continue
            # The printed cross lies inside the sixth (white-center) boundary;
            # it is not part of the six circular contours.
            group = [contours[i] for i in chain]
            try:
                center, _ = ring_center(group, k, d)
            except (ValueError, cv2.error, np.linalg.LinAlgError):
                continue
            if any(np.linalg.norm(center - p) < 5 for p in centers):
                continue
            centers.append(center)
            groups.append(group)
        if len(centers) != 5:
            failures.append(f"Found {len(centers)} ring groups, require five")
            continue
        try:
            # A plane induces a homography only in the undistorted image. Keep
            # the observations in raw pixels for calibration and reprojection.
            check_centers = np.asarray(centers)
            check_marker = marker_uv
            if k is not None:
                check_centers = undistort_pixels(check_centers, k, d)
                check_marker = undistort_pixels(marker_uv, k, d)
            indices, error = order_points(check_centers, check_marker)
        except ValueError as exc:
            failures.append(str(exc))
            continue
        return {
            "found": True,
            "points": np.asarray(centers)[indices],
            "contours": [groups[i] for i in indices],
            "marker_corners": marker_uv,
            "marker_error_px": error,
            "point_ids": GEOMETRY["point_ids"],
        }
    return {"found": False, "reason": "; ".join(failures)}


def draw_detection(image: np.ndarray, detection: dict[str, Any]) -> np.ndarray:
    vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    if detection["found"]:
        for name, point in zip(GEOMETRY["point_ids"], detection["points"], strict=True):
            uv = tuple(np.rint(point).astype(int))
            cv2.drawMarker(vis, uv, (0, 0, 255), cv2.MARKER_CROSS, 15, 1)
            cv2.putText(vis, name, (uv[0] + 8, uv[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 150, 0), 1)
        cv2.polylines(vis, [detection["marker_corners"].astype(np.int32)], True, (0, 180, 0), 1)
    return vis
