"""Fixed top-camera frames with profile and setup provenance; no arm access."""

import os
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..interface import IMAGE_SHAPE
from .board import BOARD_PATH, detect_board, draw_detection, printed_center_distance
from .cameras import identity, require_unambiguous_path
from .core import camera_role, digest, image_directory, numeric, read_yaml, require_top, stamp, write_yaml


def save_png(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    with path.open("xb") as stream:
        stream.write(encoded.tobytes())


def next_capture_path(directory: Path) -> Path:
    numbers = [
        int(path.stem[1:])
        for path in directory.iterdir()
        if path.suffix.lower() in (".png", ".yaml") and re.fullmatch(r"Q[0-9]+", path.stem)
    ]
    return directory / f"Q{max(numbers, default=0) + 1:02d}.png"


def image_record(root: Path, path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    path = path.resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Image must be in the local C01 data directory")
    meta = read_yaml(path.with_suffix(".yaml"))
    setup = read_yaml(root / "setup.yaml")
    if camera_role(meta) != camera_role(setup):
        raise ValueError("Image camera role differs from setup")
    if meta["image_sha256"] != digest(path) or meta["setup_id"] != setup["setup_id"]:
        raise ValueError("Image changed or belongs to another fixed setup")
    if meta["board_sha256"] != digest(BOARD_PATH) or meta["synthetic"] != setup["synthetic"]:
        raise ValueError("Board revision or real/synthetic mismatch")
    if printed_center_distance(meta) != printed_center_distance(setup):
        raise ValueError("Image printed board size differs from setup")
    if meta["fourcc"] != setup["fourcc"]:
        raise ValueError("Image pixel format differs from setup")
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if (
        image is None
        or [image.shape[1], image.shape[0]] != meta["image_size"]
        or meta["image_size"] != setup["image_size"]
    ):
        raise ValueError("Image resolution mismatch")
    return image, meta


def check_profile(meta: dict[str, Any], intrinsics: dict[str, Any]) -> None:
    if camera_role(meta) != camera_role(intrinsics):
        raise ValueError("Image/intrinsics mismatch: camera role")
    if printed_center_distance(meta) != printed_center_distance(intrinsics):
        raise ValueError("Image/intrinsics mismatch: printed board size")
    # Linux can renumber /dev/videoN after reconnecting the same physical camera.
    identities = [
        {k: v for k, v in item["camera_identity"].items() if k != "resolved_node"}
        for item in (meta, intrinsics)
    ]
    if identities[0] != identities[1]:
        raise ValueError("Image/intrinsics mismatch: camera_identity")
    for key in ["image_size", "fourcc", "setup_id", "board_sha256", "synthetic"]:
        if meta[key] != intrinsics[key]:
            raise ValueError("Image/intrinsics mismatch: " + key)


def preview_intrinsics(root: Path, profile: dict[str, Any]) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Use only a compatible local model for the overlay. Saved frames stay raw."""
    path = root / f"{camera_role(profile)}_intrinsics.yaml"
    if not path.is_file():
        return None, None
    intr = read_yaml(path)
    if intr.get("status") != "calibrated_unvalidated":
        return None, None
    try:
        check_profile(profile, intr)
        return numeric(intr["camera_matrix"], (3, 3)), numeric(intr["distortion_coefficients"], (5,))
    except (ValueError, KeyError, TypeError) as exc:
        print(f"Skipping preview correction ({exc})", flush=True)
        return None, None


def preview_size(width: int, height: int) -> tuple[int, int]:
    """Fit the native aspect ratio in the preview without changing saved pixels."""
    scale = min(1536 / width, 864 / height, 1000 / 640)
    return round(width * scale), round(height * scale)


def pick_pixel(root: Path, path: Path) -> None:
    image, _ = image_record(root, path)
    title = "C01 pixel inspection | click target | Q/Esc exit"
    canvas = image.copy()

    def on_click(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            canvas[:] = image
            cv2.drawMarker(canvas, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 15, 1)
            print(f"u_px={x}, v_px={y}", flush=True)

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, *preview_size(image.shape[1], image.shape[0]))
    cv2.setMouseCallback(title, on_click)
    try:
        while True:
            cv2.imshow(title, canvas)
            if (
                cv2.waitKey(30) & 255 in [27, ord("q")]
                or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
            ):
                break
    finally:
        cv2.destroyWindow(title)


def require_live_size(size) -> None:
    if tuple(size) != (IMAGE_SHAPE[1], IMAGE_SHAPE[0]):
        raise ValueError("双摄新采集要求 640×480 原图。旧轮次仅供离线复核，请另开一轮，不要缩放图片。")


def accept_capture_mode(
    root: Path, purpose: str, setup: dict[str, Any], size: list[int], fourcc: str
) -> None:
    """Adopt the first native stream of an empty round, never reinterpret saved pixels."""
    require_live_size(size)
    if size == setup["image_size"] and fourcc == setup["fourcc"]:
        return
    intr = root / f"{camera_role(setup)}_intrinsics.yaml"
    if (
        purpose != "intrinsics"
        or read_yaml(intr).get("status") != "not_calibrated"
        or any(root.rglob("*.png"))
        or any(root.rglob("Q*.yaml"))
    ):
        raise ValueError(
            f"本轮已使用 {setup['image_size']} {setup['fourcc']}，当前为 {size} {fourcc}。"
            "请恢复本轮成像模式，或另开一轮采集内参，避免混用。"
        )
    if not fourcc.isprintable() or len(fourcc) != 4:
        raise ValueError("Camera did not report a usable pixel format")
    setup.update(image_size=size, fourcc=fourcc)
    write_yaml(root / "setup.yaml", setup, archive=True)
    print(f"本轮采用相机实际输出 {size[0]}×{size[1]} {fourcc}，保留原始像素。", flush=True)


def capture(root: Path, purpose: str, device: str | None = None) -> None:
    setup = read_yaml(root / "setup.yaml")
    distance = printed_center_distance(setup)
    role = camera_role(setup)
    if purpose not in ("intrinsics", "intrinsics_validation"):
        require_top(setup)
    if setup["synthetic"]:
        raise ValueError("Real camera capture is forbidden in a synthetic session")
    require_live_size(setup["image_size"])
    path = device or setup["camera_device"]
    if not isinstance(path, str) or not path:
        raise ValueError("Set camera_device in setup.yaml after running devices, or pass --device")
    camera = identity(path)
    require_unambiguous_path(path, camera)
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise ValueError("Capture needs the graphical desktop and GUI-enabled OpenCV")
    if "GUI:                           NONE" in cv2.getBuildInformation():
        raise ValueError("This OpenCV build is headless; use the documented GUI environment for capture")
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    label = f"C01 {role}"
    if "round_number" in setup:
        label += f" round {setup['round_number']:03d}"
    width, height = setup["image_size"]
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {role} camera: {path}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*setup["fourcc"]))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, setup["fps"])
        actual = "".join(chr((int(cap.get(cv2.CAP_PROP_FOURCC)) >> (8 * i)) & 255) for i in range(4))
        ok, image = cap.read()
        if not ok or image is None:
            raise ValueError(f"Cannot read a frame from {role} camera: {path}")
        height, width = image.shape[:2]
        accept_capture_mode(root, purpose, setup, [width, height], actual)
        window = f"{label} | {purpose} | {width}x{height} | S save | Q quit"
        profile = {
            "image_size": [width, height],
            "camera_identity": camera,
            "camera_role": role,
            "fourcc": actual,
            "setup_id": setup["setup_id"],
            "board_sha256": digest(BOARD_PATH),
            "printed_center_distance_mm": distance,
            "synthetic": False,
        }
        show_board = purpose in ("intrinsics", "intrinsics_validation", "extrinsics")
        k, d = preview_intrinsics(root, profile) if show_board else (None, None)
        directory = image_directory(root, purpose)
        directory.mkdir(parents=True, exist_ok=True)
        output = next_capture_path(directory)
        print("本轮图片保存位置：", directory, flush=True)
        print("下一张：", output.name, "| S 保存，Q 退出", flush=True)
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, *preview_size(width, height))
        text_scale = min(1.0, 0.45 * width / 640)
        while True:
            detection = detect_board(image, k, d) if show_board else {"found": False}
            vis = draw_detection(image, detection)
            cv2.putText(
                vis,
                label + " | " + purpose + " | Next " + output.stem + " | S save / Q exit",
                (12, round(48 * text_scale) + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                text_scale,
                (0, 150, 255),
                2,
            )
            cv2.imshow(window, vis)
            key = cv2.waitKey(5) & 255
            if key in [27, ord("q")] or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                output = next_capture_path(directory)
                save_png(output, image)
                write_yaml(
                    output.with_suffix(".yaml"),
                    {
                        "capture_id": output.stem,
                        "captured_at": stamp(),
                        "image_sha256": digest(output),
                        "purpose": purpose,
                        **profile,
                    },
                )
                print(output, flush=True)
                output = next_capture_path(directory)
            ok, image = cap.read()
            if not ok or image is None or image.shape[:2] != (height, width):
                raise ValueError("Capture interrupted or stream mode changed. Saved images are intact.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
