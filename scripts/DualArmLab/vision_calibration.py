# 用途  校验主摄和腕摄标定，按已知目标平面将原始像素转换到底座系。
# 环境  在仓库根目录执行 conda activate dualarmlab，需要 NumPy、OpenCV 和 PyYAML。
# 入口  so101.py calibration-check 调用。视觉程序可直接导入 TopCalibration 和 load_wrist。
# 帮助  python scripts/DualArmLab/so101.py calibration-check --help
# 示例  python scripts/DualArmLab/so101.py calibration-check --calibration-dir examples/DualArmLab/calibration --pixel 299.916 280.220 --height-mm 30
# 说明  示例为合成数据。只读标定文件，不访问相机或串口，不生成机械臂动作。
"""视觉组的文件边界。主摄用原图像素，腕摄外参固定在刚性工具帧。"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING or __package__:
    from .geometry import BASE, TOOL, VERSION, base_from_camera, numbers, read_yaml, transform
    from .interface import IMAGE_SHAPE
else:
    from geometry import BASE, TOOL, VERSION, base_from_camera, numbers, read_yaml, transform
    from interface import IMAGE_SHAPE

IMAGE_WH = (IMAGE_SHAPE[1], IMAGE_SHAPE[0])
DEFAULT_DIR = Path.home() / "dualarmlab-calibration" / "C01"
TARGETS = ("cube_top", "box_opening")


@dataclass(frozen=True)
class Intrinsics:
    """对应固定的原图模式。更换机位、焦距或裁剪必须重新核对版本。"""

    calibration_id: str
    camera_id: str
    source: str
    matrix: np.ndarray
    distortion: np.ndarray
    image_wh: tuple[int, int] = IMAGE_WH


def image_size(value: object) -> tuple[int, int]:
    """Width and height of raw pixels, never the preview or ACT tensor size."""
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(type(n) is not int or n < 1 for n in value)
    ):
        raise ValueError("image_wh 原图宽高必须为两个正整数")
    return value[0], value[1]


def _camera(directory: Path, role: str) -> tuple[Intrinsics, dict[str, Any]]:
    pair = "top_to_base.yaml" if role == "top" else "wrist_to_tool.yaml"
    intr = read_yaml(directory / f"{role}_intrinsics.yaml")
    extr = read_yaml(directory / pair)
    for key in ("calibration_id", "camera_id", "source", "camera"):
        if not isinstance(intr.get(key), str) or not intr[key].strip() or intr[key] != extr.get(key):
            raise ValueError(f"{role} 内外参的 {key} 缺失或不一致")
    if intr["source"] not in ("synthetic", "real") or intr["camera"] != role:
        raise ValueError(f"{role} 来源应为 real 或 synthetic，且机位必须匹配")
    if extr.get("length_unit") != "m":
        raise ValueError(f"{pair} 的 length_unit 必须为 m")
    if intr.get("model") != "opencv_pinhole" or intr.get("pixel_space") != "raw":
        raise ValueError("V1 仅接受 opencv_pinhole 的 raw 原图，勿重复去畸变")
    wh = image_size(intr.get("image_wh"))
    # Legacy V1 extrinsics omitted image_wh and only supported 640 x 480.
    if image_size(extr.get("image_wh", IMAGE_WH)) != wh:
        raise ValueError("内外参 image_wh 不一致，非默认原图宽高须在两个文件中明确声明")
    if "fourcc" in extr and extr["fourcc"] != intr.get("fourcc"):
        raise ValueError("内外参 fourcc 不一致")
    matrix = numbers(intr.get("K"), (3, 3), "K")
    if (
        min(matrix[0, 0], matrix[1, 1]) <= 0
        or not np.allclose(matrix[2], [0, 0, 1])
        or matrix[0, 1] != 0
        or matrix[1, 0] != 0
    ):
        raise ValueError("K 的焦距须为正，检查原图内参矩阵及轴顺序")
    raw_d = intr.get("D")
    if not isinstance(raw_d, list) or len(raw_d) not in (4, 5, 8, 12, 14):
        raise ValueError("D 应为 OpenCV 针孔模型的 4/5/8/12/14 个系数")
    distortion = numbers(raw_d, (len(raw_d),), "D")
    return Intrinsics(intr["calibration_id"], intr["camera_id"], intr["source"], matrix, distortion, wh), extr


@dataclass(frozen=True)
class TopCalibration:
    """固定主摄标定。平面约定 n·p = table_d_m + height_mm / 1000。"""

    intrinsics: Intrinsics
    t_base_camera: np.ndarray
    normal: np.ndarray
    table_d_m: float
    workspace_xy_m: np.ndarray | None

    @classmethod
    def load(cls, directory: Path) -> "TopCalibration":
        intr, extr = _camera(directory.expanduser(), "top")
        if extr.get("base_frame") != BASE:
            raise ValueError(f"主摄外参 base_frame 须为 {BASE}")
        pose = transform(extr.get("T_base_camera"), "T_base_camera")
        if "T_base_board" in extr or "T_camera_board" in extr:
            derived = base_from_camera(extr.get("T_base_board"), extr.get("T_camera_board"))
            if not np.allclose(derived, pose, atol=1e-5, rtol=0):
                raise ValueError("T_base_camera 与 T_base_board @ inv(T_camera_board) 不一致，请核对矩阵方向")
        normal = numbers(extr.get("table_normal_base"), (3,), "table_normal_base")
        distance = float(numbers(extr.get("table_d_m"), (), "table_d_m"))
        if (
            not math.isclose(float(np.linalg.norm(normal)), 1, abs_tol=1e-6)
            or normal @ pose[:3, 3] <= distance
        ):
            raise ValueError("桌面法向必须为朝向主摄的单位向量，请核对 table_d_m 和矩阵方向")
        if normal @ pose[:3, 2] >= 0:
            raise ValueError("主摄光轴未指向桌面，请核对 OpenCV 光学系与 T_base_camera 的方向")
        bounds = None
        if "workspace_xy_m" in extr:
            bounds = numbers(extr["workspace_xy_m"], (2, 2), "workspace_xy_m")
            if np.any(bounds[:, 0] >= bounds[:, 1]):
                raise ValueError("workspace_xy_m 应为 [[xmin,xmax],[ymin,ymax]]")
        return cls(intr, pose, normal, distance, bounds)

    def pixel_to_base(self, pixel_uv: object, *, height_mm: float, image_wh: tuple[int, int]) -> np.ndarray:
        """原图像素与已知高度平面求交，返回底座系 XYZ（米）。不估计未知深度。"""
        if image_size(image_wh) != self.intrinsics.image_wh:
            raise ValueError(f"原图宽高与标定不符，应为 {self.intrinsics.image_wh}")
        pixel = numbers(pixel_uv, (2,), "pixel_uv")
        if np.any(pixel < 0) or np.any(pixel >= image_wh):
            raise ValueError("像素超出主摄原图")
        height = float(numbers(height_mm, (), "height_mm"))
        if height < 0:
            raise ValueError("目标平面高度不能为负")
        k, d = self.intrinsics.matrix, self.intrinsics.distortion
        try:
            xy = cv2.undistortPointsIter(
                pixel.reshape(1, 1, 2),
                k,
                d,
                None,
                None,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-10),
            ).reshape(2)
            ray = np.array([*xy, 1.0])
            projected, _ = cv2.projectPoints(ray.reshape(1, 3), np.zeros(3), np.zeros(3), k, d)
        except cv2.error as exc:
            raise ValueError("去畸变失败，请核对相机模型及 K、D") from exc
        if not np.allclose(projected.reshape(2), pixel, atol=1e-3, rtol=0):
            raise ValueError("去畸变没有收敛，无法可靠反投影")
        origin = self.t_base_camera[:3, 3]
        direction = self.t_base_camera[:3, :3] @ ray
        cosine = float(self.normal @ direction)
        if abs(cosine) < 1e-6 * np.linalg.norm(direction):
            raise ValueError("相机射线与目标平面近乎平行")
        depth = (self.table_d_m + height / 1000 - self.normal @ origin) / cosine
        if depth <= 0 or cosine >= 0:
            raise ValueError("交点不在相机前方的下视工作区，请核对高度和外参方向")
        point = origin + depth * direction
        bounds = self.workspace_xy_m
        if bounds is not None and (np.any(point[:2] < bounds[:, 0]) or np.any(point[:2] > bounds[:, 1])):
            raise ValueError("交点超出已声明的工作区")
        return numbers(point, (3,), "point_base_m")

    def project_observation(
        self,
        target: str,
        pixel_uv: object,
        *,
        height_mm: float,
        image_wh: tuple[int, int],
        frame_index: int,
        t_image_available_ns: int,
    ) -> dict[str, Any]:
        """给视觉程序预留的单点输出。保留观测时间和来源，坐标不包含接近或夹持偏移。"""
        if target not in TARGETS:
            raise ValueError(f"请指定目标平面 {TARGETS}")
        if any(type(v) is not int or v < 0 for v in (frame_index, t_image_available_ns)):
            raise ValueError("frame_index 和 t_image_available_ns 必须是非负整数")
        point = self.pixel_to_base(pixel_uv, height_mm=height_mm, image_wh=image_wh)
        return {
            "version": VERSION,
            "source": self.intrinsics.source,
            "calibration_id": self.intrinsics.calibration_id,
            "camera": "top",
            "camera_id": self.intrinsics.camera_id,
            "frame_index": frame_index,
            "t_image_available_ns": t_image_available_ns,
            "target": target,
            "pixel_uv": np.asarray(pixel_uv, dtype=float).tolist(),
            "image_wh": list(image_wh),
            "height_mm": float(height_mm),
            "base_frame": BASE,
            "point_base_m": point.tolist(),
            "workspace_checked": self.workspace_xy_m is not None,
        }


def load_wrist(directory: Path, top: TopCalibration) -> tuple[Intrinsics, np.ndarray]:
    """按需校验腕摄文件，返回腕摄内参与 T_tool_wrist，同一版本才可与主摄配对。"""
    intr, extr = _camera(directory.expanduser(), "wrist")
    if intr.calibration_id != top.intrinsics.calibration_id or intr.source != top.intrinsics.source:
        raise ValueError("主摄与腕摄的标定号或来源不一致")
    if intr.camera_id == top.intrinsics.camera_id or extr.get("tool_frame") != TOOL:
        raise ValueError(f"腕摄需独立相机标识，tool_frame 须为 {TOOL}")
    return intr, transform(extr.get("T_tool_wrist"), "T_tool_wrist")
